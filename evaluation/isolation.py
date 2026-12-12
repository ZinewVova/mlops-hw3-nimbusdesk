"""Create a fresh database for an evaluation attempt without resetting the app's data."""
import os
from contextlib import contextmanager
from uuid import uuid4

import psycopg
from psycopg import sql

from tools.bootstrap import migrate, seed


@contextmanager
def isolated_database():
    """Use a generated database name and remove only that database on exit."""
    name = "nimbus_eval_" + uuid4().hex
    with psycopg.connect(autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            with psycopg.connect(dbname=name) as fresh:
                migrate(fresh)
                seed(fresh)
            yield name
        finally:
            # Owned by this invocation; the application database is never targeted.
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


def smoke():
    """Write a marker to one attempt and verify the next attempt starts fresh."""
    marker = "isolation-" + uuid4().hex
    with isolated_database() as first:
        with psycopg.connect(dbname=first) as conn:
            conn.execute("INSERT INTO domain.records VALUES ('isolation-test', %s, '{}'::jsonb)", (marker,))
    with isolated_database() as second:
        with psycopg.connect(dbname=second) as conn:
            assert conn.execute("SELECT count(*) FROM domain.records").fetchone()[0] == 15
            assert conn.execute("SELECT count(*) FROM agent.dialogs").fetchone()[0] == 0
            assert not conn.execute("SELECT 1 FROM domain.records WHERE record_key = %s", (marker,)).fetchone()
    if first == second or os.getenv("PGDATABASE") in {first, second}:
        raise RuntimeError("Unexpected evaluation database identity")
    print("Two independent fixture databases verified; second attempt started with clean state.")


if __name__ == "__main__":
    smoke()
