"""Run one public two-turn RAG scenario on fresh databases via the agent API."""
import argparse
import json
import os
import re
from datetime import datetime, timezone
from unittest.mock import patch

import psycopg
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app import main as app
from app.provider import ModelAPI
from app.search import demo_embedding
from evaluation.isolation import isolated_database

TURNS = (
    ("Какой максимальный размер одного файла на тарифе Team?", 1024),
    ("А на Business?", 10240),
)
DOCUMENT = "upload_limits@2"


class OfflineChat:
    index_id = "offline-scenario"

    def choose_tools(self, messages, tools, **kwargs):
        if messages[-1]["role"] == "tool":
            return {"role": "assistant"}
        question = messages[-1]["content"]
        query = "Какой максимальный размер одного файла на тарифе Business?" if question == TURNS[1][0] else question
        return {"role": "assistant", "tool_calls": [{
            "id": "fixture-search", "type": "function",
            "function": {"name": "search_knowledge", "arguments": json.dumps({"query": query})},
        }]}

    def stream_answer(self, messages, **kwargs):
        question = next(message["content"] for message in reversed(messages) if message["role"] == "user")
        business = question == TURNS[1][0]
        yield f"Лимит {'Business — 10240' if business else 'Team — 1024'} МиБ. Источник: upload_limits v2."


class OfflineEmbed:
    index_id = OfflineChat.index_id

    def search_text(self, query):
        return query

    def embed(self, texts, **kwargs):
        return [demo_embedding(text) for text in texts]


def install_index(dbname, index_id, offline, *, public_only=True):
    def get_vectors(conn, model):
        return conn.execute(
            """
            SELECT v.document_id, v.version, v.chunk_id, v.embedding::text
            FROM agent.semantic_vectors AS v
            JOIN agent.chunks AS c USING (document_id, version, chunk_id)
            WHERE c.status = 'current' AND (%s OR c.scope = 'public') AND v.index_id = %s
            """, (not public_only, model),
        ).fetchall()

    with psycopg.connect(dbname=dbname) as fresh:
        if offline:
            vectors = fresh.execute(
                """
                SELECT document_id, version, chunk_id, embedding::text FROM agent.chunks
                WHERE status = 'current' AND (%s OR scope = 'public')
                """, (not public_only,)
            ).fetchall()
        else:
            with psycopg.connect() as source:
                vectors = get_vectors(source, index_id)
        count = fresh.execute(
            "SELECT count(*) FROM agent.chunks WHERE status = 'current' AND (%s OR scope = 'public')",
            (not public_only,),
        ).fetchone()[0]
        if len(vectors) != count:
            raise ValueError("Embeddings are incomplete; build the index for the requested document scope first")
        with fresh.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO agent.semantic_vectors VALUES (%s, %s, %s, %s, %s::vector)",
                [(index_id, *row) for row in vectors],
            )


def parse_events(response):
    result = []
    for entry in response.text.strip().split("\n\n"):
        if entry:
            event, data = entry.splitlines()
            result.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return result


def run_turn(client, dialog, number, config, question, expected):
    response = client.post(f"/dialogs/{dialog}/requests", json={"text": question},
                           headers={"Idempotency-Key": f"turn-{number}"})
    response.raise_for_status()
    events = parse_events(response)
    start = next(body for name, body in events if name == "start")
    saved = client.get(f"/requests/{start['request_id']}")
    saved.raise_for_status()
    answer = "".join(body["text"] for name, body in events if name == "text")
    compact = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d)", "", answer)
    return {
        "number": number, "question": question, "expected_limit_mib": expected,
        "trace_id": start["trace_id"], "answer": answer, "stored": saved.json(),
        "metrics": next((body for name, body in events if name == "done"), None),
        "error": next((body for name, body in events if name == "error"), None),
        "checks": {
            "expected_number_present": bool(re.search(rf"\b{expected}\b", compact)),
            "document_id_cited": "upload_limits" in answer,
            "stored_config_and_answer_match": (
                saved.json()["config"] == config and saved.json()["status"] == "completed"
                and saved.json()["answer"] == answer
            ),
        },
    }


def attempt(config, repeat, providers, offline):
    with isolated_database() as dbname:
        install_index(dbname, providers["EMBED"].index_id, offline)
        exporter = InMemorySpanExporter()
        env = {
            "PGDATABASE": dbname, "PGUSER": "nimbus_app", "PGPASSWORD": os.environ["APP_PASSWORD"],
            "AGENT_CONFIG": config, "RECOVER_REQUESTS": "0",
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://unused.invalid",
        }
        headers = {"Authorization": "Bearer " + os.environ["NIMBUS_TOKEN_ALICE"]}
        with patch.dict(os.environ, env), patch.object(app, "OTLPSpanExporter", return_value=exporter), patch.object(
            app.ModelAPI, "from_env", providers.get
        ), TestClient(app.api, headers=headers) as client:
            created = client.post("/dialogs")
            created.raise_for_status()
            dialog = created.json()["dialog_id"]
            turns = [run_turn(client, dialog, number, config, question, expected)
                     for number, (question, expected) in enumerate(TURNS, start=1)]

        traces = {}
        for span in exporter.get_finished_spans():
            if span.name == "agent.tool":
                traces.setdefault(f"{span.context.trace_id:032x}", []).append(dict(span.attributes))
        with psycopg.connect(dbname=dbname) as conn:
            tickets = conn.execute("SELECT count(*) FROM domain.records WHERE kind = 'tickets'").fetchone()[0]
            memory = conn.execute("SELECT count(*) FROM agent.memory").fetchone()[0]

        for turn in turns:
            tools = traces.get(turn["trace_id"], [])
            turn["tools"] = tools
            turn["checks"]["retrieved_expected_document"] = any(
                DOCUMENT in item.get("search.documents", ()) for item in tools
            )
            turn["checks"]["only_search_tools_used"] = all(
                item.get("tool.name") == "search_knowledge" for item in tools
            )
        return {
            "config": config, "repeat": repeat, "turns": turns,
            "no_ticket_or_memory_changes": tickets == 3 and memory == 0,
            "automatic_checks_passed": tickets == 3 and memory == 0
            and all(all(turn["checks"].values()) for turn in turns),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--repeats", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()

    if args.offline:
        providers = {"CHAT": OfflineChat(), "EMBED": OfflineEmbed()}
    else:
        providers = {kind: ModelAPI.from_env(kind) for kind in ("CHAT", "EMBED")}
        if not all(providers.values()):
            raise SystemExit("Configure chat and embeddings before running this scenario")

    for repeat in range(1, args.repeats + 1):
        for config in ("baseline", "candidate"):
            result = attempt(config, repeat, providers, args.offline)
            result["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
            result["offline"] = args.offline
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
