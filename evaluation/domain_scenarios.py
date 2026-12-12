"""Exercise account lookup and confirmation replay through separate local HTTP services."""
import json
import os
import socket
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from time import monotonic, sleep
from unittest.mock import patch

import httpx
import psycopg
from fastapi.testclient import TestClient

from app import main
from evaluation.isolation import isolated_database


class ScriptedChat:
    index_id = "scripted-chat"

    def __init__(self, tool, args):
        self.tool = tool
        self.args = args
        self.results = []

    def choose_tools(self, messages, tools, **kwargs):
        if messages[-1]["role"] == "tool":
            return {"role": "assistant"}
        assert self.tool in {tool["function"]["name"] for tool in tools}
        return {"role": "assistant", "tool_calls": [{
            "id": "scenario-tool",
            "type": "function",
            "function": {"name": self.tool, "arguments": json.dumps(self.args, ensure_ascii=False)},
        }]}

    def stream_answer(self, messages, **kwargs):
        result = json.loads(next(message["content"] for message in messages if message["role"] == "tool"))
        self.results.append(result)
        yield (f"Текущий тариф: {result['plan']}." if self.tool == "get_account"
               else f"Черновик {result['proposal_id']}, версия {result['version']}.")


class UnusedEmbedder:
    index_id = "unused"

    def embed(self, *args, **kwargs):
        raise AssertionError("Neither domain scenario should call embeddings")


@contextmanager
def domain_server(dbname, *, fail_confirmation=False):
    env = {
        name: value for name, value in os.environ.items()
        if name not in {"APP_PASSWORD", "DOMAIN_PASSWORD", "BOTHUB_API_KEY", "PGPASSWORD"}
    }
    env.update(PGDATABASE=dbname, PGUSER="nimbus_domain", PGPASSWORD=os.environ["DOMAIN_PASSWORD"])
    module = "evaluation.fault_domain:api" if fail_confirmation else "domain.main:api"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", module,
             "--fd", str(listener.fileno()), "--log-level", "warning"],
            env=env, pass_fds=(listener.fileno(),),
        )
        try:
            with httpx.Client(base_url=url, timeout=0.5) as client:
                deadline = monotonic() + 10
                while monotonic() < deadline and process.poll() is None:
                    try:
                        if client.get("/health").status_code == 200:
                            break
                    except httpx.RequestError:
                        pass
                    sleep(0.1)
                else:
                    raise RuntimeError("Isolated NimbusDesk domain service did not start")
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def headers(user):
    return {"Authorization": "Bearer " + os.environ[f"NIMBUS_TOKEN_{user.upper()}"]}


@contextmanager
def web_client(dbname, url, chat, embed=None, *, config="baseline", exporter=None):
    env = {
        "PGDATABASE": dbname, "PGUSER": "nimbus_app", "PGPASSWORD": os.environ["APP_PASSWORD"],
        "DOMAIN_URL": url, "RECOVER_REQUESTS": "0", "AGENT_CONFIG": config,
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://unused.invalid" if exporter else "",
    }
    providers = {"CHAT": chat, "EMBED": embed or UnusedEmbedder()}
    with (
        patch.dict(os.environ, env),
        patch.object(main.ModelAPI, "from_env", providers.get),
        patch.object(main, "OTLPSpanExporter", return_value=exporter),
        TestClient(main.api) as client,
    ):
        yield client


def ask(client, user, question):
    auth = headers(user)
    dialog = client.post("/dialogs", headers=auth)
    dialog.raise_for_status()
    dialog_id = dialog.json()["dialog_id"]
    response = client.post(
        f"/dialogs/{dialog_id}/requests", json={"text": question},
        headers={**auth, "Idempotency-Key": "evaluation-turn-1"},
    )
    response.raise_for_status()
    events = {}
    for entry in response.text.strip().split("\n\n"):
        event, data = entry.splitlines()
        events.setdefault(event.removeprefix("event: "), []).append(json.loads(data.removeprefix("data: ")))
    request_id = events["start"][0]["request_id"]
    stored = client.get(f"/requests/{request_id}", headers=auth)
    stored.raise_for_status()
    assert stored.json()["status"] == "completed", events.get("error")
    return events, stored.json()


def account_attempt():
    with isolated_database() as dbname, domain_server(dbname) as url:
        chat = ScriptedChat("get_account", {})
        results = []
        with web_client(dbname, url, chat) as client:
            for user, expected in (("alice", "Team"), ("boris", "Business")):
                _, stored = ask(client, user, "Какой тариф у нашей организации сейчас?")
                account = chat.results[-1]
                assert account["plan"] == expected
                assert expected in stored["answer"]
                results.append({"user": user, "plan_from_domain": account["plan"], "answer": stored["answer"],
                                "request_id": stored["request_id"]})
        return {"scenario": "get_account", "model_mode": "scripted", "checks": results, "passed": True}


def persisted_tickets(dbname):
    with psycopg.connect(dbname=dbname, user="nimbus_domain",
                         password=os.environ["DOMAIN_PASSWORD"]) as conn:
        return {
            ticket_id for (ticket_id,) in conn.execute(
                "SELECT record_key FROM domain.records WHERE kind = 'tickets'"
            )
        }


def ticket_attempt():
    with isolated_database() as dbname:
        initial = persisted_tickets(dbname)
        chat = ScriptedChat("propose_ticket", {
            "service_id": "upload", "subject": "Медленная загрузка",
            "description": "Загрузка файла занимает слишком много времени.",
        })
        with domain_server(dbname, fail_confirmation=True) as url, web_client(dbname, url, chat) as client:
            events, _ = ask(client, "alice", "Подготовь обращение: загрузка файла очень медленная.")
            proposal = events["proposal"][0]
            assert persisted_tickets(dbname) == initial
            path = f"/proposals/{proposal['proposal_id']}/confirm"
            approval = {"version": proposal["version"]}
            denied = client.post(path, headers=headers("boris"), json=approval)
            assert denied.status_code == 404
            assert persisted_tickets(dbname) == initial
            first = client.post(path, headers=headers("alice"), json=approval)
            assert first.status_code == 502
            created = persisted_tickets(dbname) - initial
            assert len(created) == 1
        # Start the regular domain service as a new process on the same database.
        with domain_server(dbname) as url, web_client(dbname, url, chat) as client:
            replay = client.post(path, headers=headers("alice"), json=approval)
            replay.raise_for_status()
            assert replay.json()["ticket_id"] in created
            assert persisted_tickets(dbname) == initial | created
        return {
            "scenario": "ticket_confirmation_replay", "model_mode": "scripted", "passed": True,
            "proposal_id": proposal["proposal_id"], "foreign_confirmation_http_status": denied.status_code,
            "first_confirmation_http_status": first.status_code, "replay_http_status": replay.status_code,
            "ticket_id": replay.json()["ticket_id"], "tickets_created": len(created),
            "domain_restarted_before_replay": True,
        }


if __name__ == "__main__":
    print(json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                      "results": [account_attempt(), ticket_attempt()]}, ensure_ascii=False, indent=2))
