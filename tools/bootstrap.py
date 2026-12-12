"""Apply numbered migrations or insert the original data without replacing rows."""
import json
import os
import sys
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from app.search import demo_embedding

ROOT = Path(__file__).resolve().parents[1]
KEYS = {
    "identities": ("user_id",),
    "accounts": ("tenant_id",),
    "service_statuses": ("service_id", "region"),
    "tickets": ("ticket_id",),
}


def migrate(conn):
    conn.execute("SELECT pg_advisory_xact_lock(30101)")
    for role, setting in [("nimbus_app", "APP_PASSWORD"), ("nimbus_domain", "DOMAIN_PASSWORD")]:
        if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (role,)).fetchone():
            conn.execute(sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                sql.Identifier(role), sql.Literal(os.environ[setting])
            ))
    conn.execute("CREATE TABLE IF NOT EXISTS public.migrations (name text PRIMARY KEY)")
    for path in sorted((ROOT / "migrations").glob("*.sql")):
        if not conn.execute("SELECT 1 FROM public.migrations WHERE name=%s", (path.name,)).fetchone():
            conn.execute(path.read_text())
            conn.execute("INSERT INTO public.migrations VALUES (%s)", (path.name,))


def seed(conn):
    state = json.loads((ROOT / "data/service_state.json").read_text())
    for kind, fields in KEYS.items():
        for row in state[kind]:
            key = ":".join(row[field] for field in fields)
            conn.execute("INSERT INTO domain.records VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                         (kind, key, Jsonb(row)))
    for line in (ROOT / "data/knowledge.jsonl").read_text().splitlines():
        doc = json.loads(line)
        vector = demo_embedding(doc["title"] + " " + doc["text"])
        conn.execute(
            "INSERT INTO agent.chunks VALUES (%s,%s,0,%s,%s,%s,%s,%s,%s::vector) ON CONFLICT DO NOTHING",
            (doc["document_id"], doc["version"], doc["title"], doc["text"],
             doc["scope"], doc["tenant_id"], doc["status"], str(vector)),
        )


if __name__ == "__main__":
    with psycopg.connect() as connection:
        {"migrate": migrate, "seed": seed}[sys.argv[1]](connection)
