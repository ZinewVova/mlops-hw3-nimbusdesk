"""Run against real PostgreSQL as the domain role, rolling back test writes."""
from contextlib import nullcontext
import os

import psycopg
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

from domain import main


def headers(name):
    return {"Authorization": "Bearer " + os.environ[f"NIMBUS_TOKEN_{name}"]}


def test_domain_read_access():
    with TestClient(main.api) as client:
        assert client.get("/account").status_code == 401
        for user, plan, region in (("ALICE", "Team", "eu"), ("BORIS", "Business", "us")):
            assert client.get("/account", headers=headers(user)).json()["plan"] == plan
            assert client.get("/status/upload", headers=headers(user)).json()["region"] == region
        assert client.get("/status/unknown", headers=headers("ALICE")).status_code == 422
        assert client.get("/tickets/T100", headers=headers("ALICE")).status_code == 200
        assert client.get("/tickets/T100", headers=headers("ANTON")).status_code == 404
        assert client.get("/tickets/T100", headers=headers("OLGA")).status_code == 200
        assert client.get("/tickets/T100", headers=headers("BORIS")).status_code == 404


def test_confirmation_is_owner_bound_versioned_and_replayable(monkeypatch):
    with psycopg.connect(row_factory=dict_row) as conn:
        monkeypatch.setattr(main.psycopg, "connect", lambda **kwargs: nullcontext(conn))
        with TestClient(main.api) as client:
            alice = headers("ALICE")
            content = {"service_id": "upload", "subject": "Fixture", "description": "Test draft"}
            initial = conn.execute("SELECT count(*) AS n FROM domain.records WHERE kind = 'tickets'").fetchone()["n"]
            response = client.post("/proposals", headers=alice, json=content)
            assert response.status_code == 201
            proposal = "/proposals/" + response.json()["proposal_id"]
            assert conn.execute("SELECT count(*) AS n FROM domain.records WHERE kind = 'tickets'").fetchone()["n"] == initial
            assert client.post(proposal + "/confirm", headers=headers("OLGA"),
                               json={"version": 1}).status_code == 404

            content["description"] = "Edited draft"
            response = client.put(proposal, headers=alice, json={"version": 1, "content": content})
            assert response.json()["version"] == 2
            assert client.post(proposal + "/confirm", headers=alice,
                               json={"version": 1}).status_code == 409
            first = client.post(proposal + "/confirm", headers=alice, json={"version": 2})
            replay = client.post(proposal + "/confirm", headers=alice, json={"version": 2})
            assert first.status_code == replay.status_code == 200
            assert first.json() == replay.json()
            assert replay.json()["description"] == "Edited draft"
            assert conn.execute("SELECT count(*) AS n FROM domain.records WHERE kind = 'tickets'").fetchone()["n"] == initial + 1
        conn.rollback()
