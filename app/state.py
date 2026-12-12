"""Persistent conversation requests and personal memory."""
from uuid import UUID, uuid4

import psycopg
from fastapi import HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import Field

from domain.contracts import Input


class MemoryFact(Input):
    fact: str = Field(min_length=1, max_length=1000)


class UpdateFact(MemoryFact):
    version: int = Field(ge=1)


def create_dialog(identity):
    dialog_id = uuid4()
    with psycopg.connect() as conn:
        conn.execute("INSERT INTO agent.dialogs (dialog_id, tenant_id, user_id) VALUES (%s,%s,%s)",
                     (dialog_id, identity.tenant_id, identity.user_id))
    return dialog_id


def owned_dialog(conn, dialog_id, identity, *, lock=False):
    query = """
        SELECT dialog_id FROM agent.dialogs WHERE dialog_id = %s AND tenant_id = %s AND user_id = %s
    """
    if lock:
        query += " FOR UPDATE"
    if not conn.execute(query, (dialog_id, identity.tenant_id, identity.user_id)).fetchone():
        raise HTTPException(404, "Dialog not found")


def begin_request(dialog_id, identity, key, question, config):
    with psycopg.connect(row_factory=dict_row) as conn:
        owned_dialog(conn, dialog_id, identity, lock=True)
        previous = conn.execute(
            "SELECT * FROM agent.requests WHERE dialog_id = %s AND idempotency_key = %s",
            (dialog_id, key),
        ).fetchone()
        if previous:
            if previous["question"] != question:
                raise HTTPException(409, "Idempotency key already used with different content")
            return previous, False
        if conn.execute(
            "SELECT 1 FROM agent.requests WHERE dialog_id = %s AND status = 'running'", (dialog_id,)
        ).fetchone():
            raise HTTPException(409, "Dialog already has a running request")
        row = conn.execute(
            """
            INSERT INTO agent.requests (request_id, dialog_id, idempotency_key, question, config, status)
            VALUES (%s, %s, %s, %s, %s, 'running') RETURNING *
            """,
            (uuid4(), dialog_id, key, question, config),
        ).fetchone()
        return row, True


def finish_request(request_id: UUID, status: str, answer: str | None = None, draft=None):
    with psycopg.connect() as conn:
        conn.execute(
            """
            UPDATE agent.requests SET status = %s, answer = %s, draft = %s, finished_at = now()
            WHERE request_id = %s AND status = 'running'
            """, (status, answer, Jsonb(draft) if draft is not None else None, request_id),
        )


def recover_requests():
    # Compose runs a single application worker. A running row from a previous
    # process cannot have a live executor after this worker starts.
    with psycopg.connect() as conn:
        conn.execute("""
            UPDATE agent.requests SET status = 'failed', finished_at = now() WHERE status = 'running'
        """)


def history(dialog_id, identity):
    with psycopg.connect(row_factory=dict_row) as conn:
        owned_dialog(conn, dialog_id, identity)
        rows = conn.execute(
            """
            SELECT question, answer FROM agent.requests WHERE dialog_id = %s AND status = 'completed'
            ORDER BY created_at DESC, request_id DESC LIMIT 8
            """, (dialog_id,),
        ).fetchall()
    return [
        {"role": role, "content": row[key]}
        for row in reversed(rows)
        for role, key in (("user", "question"), ("assistant", "answer"))
    ]


def latest_draft(dialog_id, identity):
    with psycopg.connect(row_factory=dict_row) as conn:
        owned_dialog(conn, dialog_id, identity)
        row = conn.execute(
            """
            SELECT draft FROM agent.requests
            WHERE dialog_id = %s AND status = 'completed' AND draft IS NOT NULL
            ORDER BY created_at DESC, request_id DESC LIMIT 1
            """, (dialog_id,),
        ).fetchone()
    return row["draft"] if row else None


def request_status(request_id, identity):
    with psycopg.connect(row_factory=dict_row) as conn:
        row = conn.execute(
            """
            SELECT r.request_id, r.dialog_id, r.status, r.config, r.answer
            FROM agent.requests r JOIN agent.dialogs d USING (dialog_id)
            WHERE r.request_id = %s AND d.tenant_id = %s AND d.user_id = %s
            """, (request_id, identity.tenant_id, identity.user_id),
        ).fetchone()
    if not row:
        raise HTTPException(404, "Request not found")
    return row


def write_fact(identity, provider, fact, memory_id=None, version=None):
    new = memory_id is None
    memory_id = memory_id or uuid4()
    with psycopg.connect(row_factory=dict_row) as conn:
        if not new:
            existing = conn.execute(
                """
                SELECT 1 FROM agent.memory
                WHERE memory_id = %s AND tenant_id = %s AND user_id = %s
                  AND version = %s AND NOT deleted FOR UPDATE
                """, (memory_id, identity.tenant_id, identity.user_id, version),
            ).fetchone()
            if not existing:
                raise HTTPException(404, "Active memory version not found")
        vector = str(provider.embed([fact])[0])
        if new:
            return conn.execute(
                """
                INSERT INTO agent.memory (memory_id, tenant_id, user_id, fact, index_id, embedding)
                VALUES (%s,%s,%s,%s,%s,%s::vector) RETURNING memory_id, version, fact
                """, (memory_id, identity.tenant_id, identity.user_id, fact, provider.index_id, vector),
            ).fetchone()
        return conn.execute(
            """
            UPDATE agent.memory SET fact = %s, index_id = %s, embedding = %s::vector, version = version + 1
            WHERE memory_id = %s RETURNING memory_id, version, fact
            """, (fact, provider.index_id, vector, memory_id),
        ).fetchone()


def delete_fact(identity, memory_id, version):
    with psycopg.connect() as conn:
        deleted = conn.execute(
            """
            UPDATE agent.memory SET deleted = true, version = version + 1,
                fact = NULL, embedding = NULL, index_id = NULL
            WHERE memory_id = %s AND tenant_id = %s AND user_id = %s
                AND version = %s AND NOT deleted
            RETURNING memory_id
            """, (memory_id, identity.tenant_id, identity.user_id, version),
        ).fetchone()
        if not deleted:
            raise HTTPException(404, "Active memory version not found")


def relevant_memory(identity, provider, question):
    owner = (identity.tenant_id, identity.user_id, provider.index_id)
    scope = "tenant_id = %s AND user_id = %s AND index_id = %s AND NOT deleted"
    with psycopg.connect(row_factory=dict_row) as conn:
        if not conn.execute(f"SELECT 1 FROM agent.memory WHERE {scope} LIMIT 1", owner).fetchone():
            return []
        vector = str(provider.embed([question])[0])
        return conn.execute(
            f"""
            SELECT memory_id, version, fact FROM agent.memory WHERE {scope}
            ORDER BY embedding <=> %s::vector, memory_id LIMIT 3
            """, (*owner, vector),
        ).fetchall()
