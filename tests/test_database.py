"""Integration checks against the seeded Compose database as the app role."""
import os

import psycopg
import pytest

from app.search import preview_sources

pytestmark = pytest.mark.skipif(os.getenv("PGUSER") != "nimbus_app",
                                reason="requires the seeded Compose instance")


def test_example_finds_current_public_source():
    result = preview_sources("Можно загрузить файл 800 МиБ на Team?")
    assert (result[0]["document_id"], result[0]["version"]) == ("upload_limits", 2)
    assert "1024 МиБ" in result[0]["body"]


def test_app_cannot_read_domain_tables():
    with psycopg.connect() as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("SELECT * FROM domain.records")


def test_semantic_search_filters_before_ranking(monkeypatch):
    from contextlib import nullcontext
    from uuid import uuid4

    from psycopg.rows import dict_row

    from app.auth import Identity
    from app.search import semantic_sources

    index = f"test-{uuid4()}"
    with psycopg.connect(row_factory=dict_row) as conn:
        conn.execute(
            """
            INSERT INTO agent.semantic_vectors
            SELECT %s, document_id, version, chunk_id, '[1, 0]'::vector
            FROM agent.chunks
            WHERE document_id IN (
                'upload_limits', 'public_links', 'aurora_rules',
                'borealis_rules', 'aurora_operator_note'
            )
            """,
            (index,),
        )
        try:
            monkeypatch.setattr(psycopg, "connect", lambda **kwargs: nullcontext(conn))
            for identity, private_docs in (
                (None, set()),
                (Identity("alice", "aurora", "user"), {"aurora_rules"}),
                (Identity("boris", "borealis", "user"), {"borealis_rules"}),
                (Identity("olga", "aurora", "operator"), {"aurora_rules", "aurora_operator_note"}),
                (Identity("operator", "borealis", "operator"), {"borealis_rules"}),
            ):
                rows = semantic_sources([1, 0], index, identity)
                assert {row["document_id"] for row in rows} == {
                    "upload_limits", "public_links", *private_docs,
                }
                assert next(row for row in rows if row["document_id"] == "upload_limits")["version"] == 2
        finally:
            conn.rollback()


def test_dialog_history_replay_and_isolation(monkeypatch):
    from contextlib import nullcontext

    from fastapi import HTTPException
    from psycopg.rows import dict_row

    from app import state
    from app.auth import Identity

    alice, anton = Identity("alice", "aurora", "user"), Identity("anton", "aurora", "user")
    with psycopg.connect(row_factory=dict_row) as conn:
        monkeypatch.setattr(state.psycopg, "connect", lambda **kw: nullcontext(conn))
        dialog = state.create_dialog(alice)
        request, created = state.begin_request(dialog, alice, "same", "Question", "baseline")
        assert created
        assert state.begin_request(dialog, alice, "same", "Question", "candidate")[1] is False
        with pytest.raises(HTTPException) as conflict:
            state.begin_request(dialog, alice, "other", "Question", "baseline")
        assert conflict.value.status_code == 409
        with pytest.raises(HTTPException) as changed:
            state.begin_request(dialog, alice, "same", "Different", "baseline")
        assert changed.value.status_code == 409
        assert state.history(dialog, alice) == []
        state.finish_request(request["request_id"], "completed", "Answer")
        assert state.history(dialog, alice) == [
            {"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"},
        ]
        assert state.request_status(request["request_id"], alice)["config"] == "baseline"
        with pytest.raises(HTTPException) as forbidden:
            state.history(dialog, anton)
        assert forbidden.value.status_code == 404
        cancelled, _ = state.begin_request(dialog, alice, "other", "Cancelled", "candidate")
        state.finish_request(cancelled["request_id"], "cancelled")
        assert len(state.history(dialog, alice)) == 2
        conn.rollback()


def test_memory_updates_and_deletes_for_owner_only(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    from fastapi import HTTPException
    from psycopg.rows import dict_row

    from app import state
    from app.auth import Identity

    alice, anton = Identity("alice", "aurora", "user"), Identity("anton", "aurora", "user")
    provider = MagicMock()
    provider.index_id = "test-memory"
    provider.embed.return_value = [[1, 0]]
    with psycopg.connect(row_factory=dict_row) as conn:
        monkeypatch.setattr(state.psycopg, "connect", lambda **kw: nullcontext(conn))
        inserted = state.write_fact(alice, provider, "Linux")
        assert state.relevant_memory(anton, provider, "Which OS?") == []
        with pytest.raises(HTTPException):
            state.write_fact(anton, provider, "Windows", inserted["memory_id"], 1)
        assert state.relevant_memory(alice, provider, "Which OS?")[0]["fact"] == "Linux"
        updated = state.write_fact(alice, provider, "macOS", inserted["memory_id"], 1)
        assert updated["version"] == 2
        assert state.relevant_memory(alice, provider, "Which OS?")[0]["fact"] == "macOS"
        state.delete_fact(alice, inserted["memory_id"], 2)
        assert state.relevant_memory(alice, provider, "Which OS?") == []
        conn.rollback()
