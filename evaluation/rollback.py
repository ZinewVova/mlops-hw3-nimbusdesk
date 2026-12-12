"""Switch versions and verify that a single fixture database keeps its state."""

import json

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from evaluation.domain_scenarios import ScriptedChat, domain_server, headers, persisted_tickets, web_client
from evaluation.full_scenario import OfflineEmbed, parse_events
from evaluation.isolation import isolated_database
from evaluation.memory_scenario import ReadMemoryChat


def send(client, auth, dialog_id, number, question):
    response = client.post(f"/dialogs/{dialog_id}/requests", headers={**auth, "Idempotency-Key": str(number)},
                           json={"text": question})
    response.raise_for_status()
    events = dict(parse_events(response))
    assert "done" in events, events.get("error")
    return events


def main():
    auth = headers("alice")
    observations = []
    with isolated_database() as dbname, domain_server(dbname) as domain_url:
        initial_tickets = persisted_tickets(dbname)
        chat = ScriptedChat("propose_ticket", {
            "service_id": "search", "subject": "Тест отката", "description": "Синтетическое обращение.",
        })
        with web_client(dbname, domain_url, chat, OfflineEmbed()) as client:
            created = client.post("/dialogs", headers=auth)
            created.raise_for_status()
            dialog_id = created.json()["dialog_id"]
            memory = client.post("/memory", headers=auth, json={"fact": "Три коротких пункта"})
            memory.raise_for_status()
            draft = send(client, auth, dialog_id, 0, "Подготовь тестовое обращение")["proposal"]
            approval = client.post(f"/proposals/{draft['proposal_id']}/confirm", headers=auth,
                                   json={"version": draft["version"]})
            approval.raise_for_status()
            ticket_id = approval.json()["ticket_id"]
        for number, config in enumerate(("baseline", "candidate", "baseline"), 1):
            history_span = InMemorySpanExporter()
            with web_client(dbname, domain_url, ReadMemoryChat(), OfflineEmbed(), config=config,
                            exporter=history_span) as client:
                start = send(client, auth, dialog_id, number, "Какой формат ответа я предпочитаю?")["start"]
                stored = client.get(f"/requests/{start['request_id']}", headers=auth)
                stored.raise_for_status()
                assert stored.json()["config"] == config
                assert "Три коротких пункта" in stored.json()["answer"]
            assert persisted_tickets(dbname) == initial_tickets | {ticket_id}
            trace_config = next(
                span.attributes["agent.config"] for span in history_span.get_finished_spans()
                if span.name == "agent.turn" and f"{span.context.trace_id:032x}" == start["trace_id"]
            )
            assert trace_config == config
            observations.append({"config": config, "request_id": start["request_id"],
                                 "trace_id": start["trace_id"]})
    print(json.dumps({"model_mode": "scripted", "dialog_id": dialog_id, "ticket_id": ticket_id,
                      "memory_preserved": True, "new_ticket_count": 1, "observations": observations}))


if __name__ == "__main__":
    main()
