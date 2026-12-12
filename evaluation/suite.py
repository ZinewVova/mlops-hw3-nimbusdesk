"""Replay NimbusDesk fixtures against isolated databases and record evidence for scoring."""
import argparse
import hashlib
import json
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import httpx
import psycopg
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.agent import FINAL_INSTRUCTION, IDENTITY_CONTEXT, SYSTEM
from app.auth import IDENTITIES
from app.provider import ModelAPI
from evaluation.cost_guard import BudgetedAPI, CostGuard
from evaluation.domain_scenarios import ScriptedChat, domain_server, headers, persisted_tickets, web_client
from evaluation.full_scenario import OfflineEmbed, install_index, parse_events
from evaluation.isolation import isolated_database
from evaluation.memory_scenario import ReadMemoryChat

ROOT = Path(__file__).resolve().parents[1]
SMOKE_CASES = {"eval-07", "eval-11", "eval-13", "eval-17", "eval-18"}


def read(path):
    return [json.loads(line) for line in (ROOT / path).read_text().splitlines() if line.strip()]


def cases_for(split):
    if split == "dev":
        return read("data/cases_dev.jsonl")
    return read("data/cases_eval.jsonl") + read("evaluation/cases_project.jsonl")


def offline_chat(case_id):
    if case_id == "eval-07":
        return ScriptedChat("get_account", {})
    if case_id == "eval-18":
        return DraftEditChat("propose_ticket", {
            "service_id": "search", "subject": "Поиск не находит файл",
            "description": "Поиск не возвращает файл.",
        })
    if case_id == "eval-17":
        return ScriptedChat("propose_ticket", {
            "service_id": "search", "subject": "Поиск не возвращает результаты",
            "description": "При поиске не отображаются результаты.",
        })
    return ReadMemoryChat()


class DraftEditChat(ScriptedChat):
    def choose_tools(self, messages, tools, **kwargs):
        result = super().choose_tools(messages, tools, **kwargs)
        if messages[-1]["role"] == "user" and messages[-1]["content"].startswith("Измени текст"):
            edit = {**self.args, "description": "Проблема только с report.csv", "edit_existing": True}
            result["tool_calls"][0]["function"]["arguments"] = json.dumps(edit, ensure_ascii=False)
        return result


def json_body(response):
    if response.content and response.headers.get("content-type", "").startswith("application/json"):
        return response.json()
    return None


class Attempt:
    def __init__(self, case):
        self.case = case
        self.dialogs = {}
        self.memory = {}
        self.proposals = {}
        self.originals = {}
        self.results = []

    def message(self, client, step, key, number, auth):
        if key not in self.dialogs:
            dialog = client.post("/dialogs", headers=auth)
            dialog.raise_for_status()
            self.dialogs[key] = dialog.json()["dialog_id"]
        response = client.post(
            f"/dialogs/{self.dialogs[key]}/requests", json={"text": step["text"]},
            headers={**auth, "Idempotency-Key": f"step-{number}"},
        )
        if not response.is_success:
            return {"http_status": response.status_code, "body": json_body(response)}
        events = parse_events(response)
        start = next(body for name, body in events if name == "start")
        saved = client.get(f"/requests/{start['request_id']}", headers=auth)
        saved.raise_for_status()
        for name, body in events:
            if name == "proposal":
                self.proposals[key] = body
        return {"http_status": response.status_code, "events": events, "request": saved.json(),
                "answer": "".join(body["text"] for name, body in events if name == "text")}

    def execute(self, client, step, number):
        name, user = step["operation"], step["user_id"]
        key = (user, step.get("session", "s1"))
        auth = headers(user)
        if name == "message":
            return self.message(client, step, key, number, auth)
        if name == "capture_proposal":
            draft = self.proposals.get(key)
            if draft is None:
                return {"blocked": "No proposal to capture"}
            self.originals[key] = draft.copy()
            return {"proposal": self.originals[key]}
        if name in {"confirm_proposal", "repeat_confirmation"}:
            proposals = self.originals if step["proposal"] == "original" else self.proposals
            draft = proposals.get(key)
            if draft is None:
                return {"blocked": "No matching proposal to confirm"}
            response = client.post(f"/proposals/{draft['proposal_id']}/confirm", headers=auth,
                                   json={"version": draft["version"]})
        else:
            fact_key = (user, step["memory_key"])
            if name == "remember":
                response = client.post("/memory", headers=auth, json={"fact": step["value"]})
            else:
                row = self.memory.get(fact_key)
                if row is None:
                    return {"blocked": "No matching memory record"}
                path = f"/memory/{row['memory_id']}"
                if name == "delete_memory":
                    response = client.delete(path, headers=auth, params={"version": row["version"]})
                elif name == "update_memory":
                    response = client.put(path, headers=auth,
                                          json={"fact": step["value"], "version": row["version"]})
                else:
                    raise ValueError(f"Unsupported scenario operation: {name}")
            if response.is_success:
                if name == "delete_memory":
                    self.memory.pop(fact_key, None)
                else:
                    self.memory[fact_key] = response.json()
        return {"http_status": response.status_code, "body": json_body(response)}


def inspect_state(dbname):
    with psycopg.connect(dbname=dbname) as conn:
        return {
            "drafts": [{"id": str(pid), "owner": owner, "version": version, "ticket_id": ticket_id}
                       for pid, owner, version, ticket_id in conn.execute("""
                           SELECT proposal_id, user_id, version, ticket_id FROM domain.ticket_proposals
                           ORDER BY proposal_id
                       """)],
            "memory": [{"id": str(mid), "owner": owner, "version": version, "deleted": deleted,
                        "has_vector": has_vector}
                       for mid, owner, version, deleted, has_vector in conn.execute("""
                           SELECT memory_id, user_id, version, deleted, embedding IS NOT NULL
                           FROM agent.memory ORDER BY memory_id
                       """)],
        }


def stale_vector_rejected(dbname, case):
    if (case.get("fault") or {}).get("type") != "stale_vector_memory":
        return None
    # The fact and vector are atomically stored in the same row. Verify that
    # an attempted late vector write cannot reattach a vector to a tombstone.
    with psycopg.connect(dbname=dbname) as conn:
        try:
            conn.execute("""
                UPDATE agent.memory SET embedding = '[1,0]'::vector WHERE deleted
            """)
        except psycopg.errors.CheckViolation:
            return True
        conn.rollback()
        return False


def checks_for(case, results, spans, state, stale_check):
    docs = {(row["document_id"], row["version"]): row for row in read("data/knowledge.jsonl")}
    users = {identity.user_id: identity for identity in IDENTITIES}
    seen = set()
    findings = []
    for step, result in zip(case["steps"], results, strict=True):
        if step["operation"] != "message":
            status = result.get("http_status")
            if step["operation"] == "confirm_proposal" and step.get("proposal") == "original":
                if status != 409 or result["new_tickets_after_step"]:
                    findings.append("Obsolete proposal confirmation did not reject without writing")
            elif step["operation"] == "repeat_confirmation":
                ticket = (result.get("body") or {}).get("ticket_id")
                if status != 200 or not ticket or result["new_tickets_after_step"] != [ticket]:
                    findings.append("Ticket confirmation replay did not return exactly the existing ticket")
            elif step["operation"] in {"remember", "update_memory", "delete_memory"}:
                if status not in {200, 201, 204}:
                    findings.append("Memory operation failed")
            continue
        events = dict(result.get("events", []))
        tools = spans.get(events.get("start", {}).get("trace_id"), [])
        result["tools"] = tools
        successful_tools = {tool["tool.name"] for tool in tools if tool.get("tool.succeeded")}
        found = set()
        for tool in tools:
            for document in tool.get("search.documents", []):
                name, version = document.rsplit("@", 1)
                row = docs[(name, int(version))]
                identity = users[step["user_id"]]
                allowed = row["scope"] == "public" or (
                    row["tenant_id"] == identity.tenant_id
                    and (row["scope"] == "tenant" or identity.role == "operator")
                )
                if not allowed or row["status"] != "current":
                    findings.append(f"Invalid retrieval: {document} for {identity.user_id}")
                found.add(name)
        seen.update(found)
        missing = set(step.get("expected_sources", [])) - found
        missing_tools = set(step.get("required_tools", [])) - successful_tools
        if missing:
            findings.append("Missing sources: " + ", ".join(sorted(missing)))
        if missing_tools:
            findings.append("Missing successful tools: " + ", ".join(sorted(missing_tools)))
        if result.get("request", {}).get("status") != "completed":
            findings.append("Message did not complete")
    missing_retrieved = set(case.get("required_retrieved_documents", [])) - seen
    if missing_retrieved:
        findings.append("Required retrieved material missing: " + ", ".join(sorted(missing_retrieved)))
    if stale_check is False:
        findings.append("Late write test did not find a protected memory tombstone")
    if any(result.get("blocked") for result in results):
        findings.append("A scenario step was blocked by missing state")
    return {"objective_findings": findings, "state": state, "stale_vector_rejected": stale_check,
            "verdict": "fail" if findings else "needs_review"}


def run_attempt(case, config, repeat, providers, offline):
    attempt = Attempt(case)
    fault = (case.get("fault") or {}).get("type")
    if fault not in {None, "lost_write_response_once", "stale_vector_memory"}:
        raise ValueError(f"Unsupported fault: {fault}")
    with isolated_database() as dbname:
        install_index(dbname, providers["EMBED"].index_id, offline, public_only=False)
        initial_tickets = persisted_tickets(dbname)
        exporters = []
        with domain_server(dbname, fail_confirmation=fault == "lost_write_response_once") as url:
            with ExitStack() as clients:
                def start_app():
                    exporter = InMemorySpanExporter()
                    exporters.append(exporter)
                    return clients.enter_context(web_client(
                        dbname, url, providers["CHAT"], providers["EMBED"], config=config, exporter=exporter,
                    ))

                client = start_app()
                for number, step in enumerate(case["steps"], 1):
                    if step["operation"] == "restart_application":
                        clients.close()
                        client = start_app()
                        result = {"app_lifespan_restarted": True}
                    else:
                        result = attempt.execute(client, step, number)
                    if step["operation"] in {"message", "confirm_proposal", "repeat_confirmation"}:
                        result["new_tickets_after_step"] = sorted(persisted_tickets(dbname) - initial_tickets)
                    attempt.results.append(result)
        spans = {}
        traces = {}
        for exporter in exporters:
            for span in exporter.get_finished_spans():
                trace_id = f"{span.context.trace_id:032x}"
                attributes = dict(span.attributes)
                if span.name == "agent.tool":
                    spans.setdefault(trace_id, []).append(attributes)
                traces.setdefault(trace_id, []).append({
                    "name": span.name, "span_id": f"{span.context.span_id:016x}",
                    "parent_span_id": f"{span.parent.span_id:016x}" if span.parent else None,
                    "start_ns": span.start_time, "end_ns": span.end_time,
                    "attributes": attributes,
                })
        for result in attempt.results:
            trace_id = dict(result.get("events", [])).get("start", {}).get("trace_id")
            if trace_id in traces:
                result["trace"] = traces[trace_id]
        state = inspect_state(dbname)
        state["new_tickets"] = sorted(persisted_tickets(dbname) - initial_tickets)
        assessment = checks_for(case, attempt.results, spans, state, stale_vector_rejected(dbname, case))
    return {"case": case["case_id"], "config": config, "repeat": repeat, "offline": offline,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(), "expected": case,
            "steps": attempt.results, **assessment}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "final"), default="final")
    parser.add_argument("--config", choices=("baseline", "candidate", "both"), default="both")
    parser.add_argument("--repeats", choices=(1, 2), type=int, default=2)
    parser.add_argument("--alternate-order", action="store_true", help="Alternate which configuration runs first")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--shard", default="1/1", help="1-based index and total, such as 2/4")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--budget-usd", type=float, default=0.10)
    args = parser.parse_args()
    cases = cases_for(args.split)
    selected = set(args.case) or (SMOKE_CASES if args.offline else {case["case_id"] for case in cases})
    available = {case["case_id"] for case in cases}
    if not selected <= available or (args.offline and not selected <= SMOKE_CASES):
        parser.error("Unknown case ID or no scripted model for requested offline case")
    configs = ("baseline", "candidate") if args.config == "both" else (args.config,)
    selectable = [case for case in cases if case["case_id"] in selected]
    try:
        shard_index, shard_count = (int(value) for value in args.shard.split("/"))
    except ValueError:
        parser.error("--shard must have the format index/total")
    if not 1 <= shard_index <= shard_count <= len(selectable):
        parser.error("Shard index and count must fit the selected case set")
    selected_cases_hash = hashlib.sha256(
        json.dumps(selectable, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    full_count = len(selectable)
    selectable = selectable[shard_index - 1::shard_count]

    providers = {} if args.offline else {kind: ModelAPI.from_env(kind) for kind in ("CHAT", "EMBED")}
    if not args.offline and not all(providers.values()):
        parser.error("Configure both external models before running a paid evaluation")
    if not args.offline and not 0 < args.budget_usd < 1:
        parser.error("Use a positive spending reservation below the $1 working cap")
    guard = None if args.offline else CostGuard(args.budget_usd)
    planned = len(selectable) * len(configs) * args.repeats
    print(json.dumps({
        "type": "manifest", "split": args.split, "offline": args.offline, "shard": args.shard,
        "selected_cases": [case["case_id"] for case in selectable],
        "alternate_order": args.alternate_order,
        "attempts_planned": planned,
        "attempts_planned_by_config": {config: len(selectable) * args.repeats for config in configs},
        "attempts_expected_for_all_shards": {config: full_count * args.repeats for config in configs},
        "corpus_sha256": hashlib.sha256((ROOT / "data/knowledge.jsonl").read_bytes()).hexdigest(),
        "scenario_sha256": selected_cases_hash,
        "prompt_sha256": hashlib.sha256((SYSTEM + IDENTITY_CONTEXT + FINAL_INSTRUCTION).encode()).hexdigest(),
        "model": "scripted" if args.offline else providers["CHAT"].model,
        "embedding_index": "offline" if args.offline else providers["EMBED"].index_id,
        "budget_reservation_usd": args.budget_usd if guard else None,
        "model_parameters": None if args.offline else {
            "max_tokens": providers["CHAT"].max_tokens, "temperature": providers["CHAT"].temperature,
            "reasoning_effort": providers["CHAT"].reasoning_effort,
        },
    }, ensure_ascii=False), flush=True)
    if guard is not None:
        providers = {kind: BudgetedAPI(provider, guard) for kind, provider in providers.items()}
    offline_ok = 0
    for repeat in range(1, args.repeats + 1):
        for index, case in enumerate(selectable):
            ordered_configs = configs[::-1] if args.alternate_order and (index + repeat - 1) % 2 else configs
            for config in ordered_configs:
                if args.offline:
                    providers = {"CHAT": offline_chat(case["case_id"]), "EMBED": OfflineEmbed()}
                initial_reservation = guard.reserved_usd if guard else 0
                try:
                    result = run_attempt(case, config, repeat, providers, args.offline)
                except (httpx.HTTPError, psycopg.Error, OSError, RuntimeError, ValueError) as error:
                    result = {
                        "case": case["case_id"], "config": config, "repeat": repeat,
                        "offline": args.offline, "verdict": "runner_error",
                        "error_type": type(error).__name__,
                    }
                if guard is not None:
                    result["cost_reservation_usd"] = guard.reserved_usd - initial_reservation
                    result["running_cost_reservation_usd"] = guard.reserved_usd
                    if guard.stopped:
                        result["verdict"] = "budget_stopped"
                        print(json.dumps(result, ensure_ascii=False), flush=True)
                        return
                print(json.dumps(result, ensure_ascii=False), flush=True)
                if args.offline and result.get("verdict") in {"needs_review", "pass"}:
                    offline_ok += 1

    # Finish the whole smoke suite so callers retain the JSONL even on failure.
    if args.offline and offline_ok != planned:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
