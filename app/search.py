"""Offline search fixture for checking the pipeline before choosing a provider."""
import hashlib
import re

import psycopg
from psycopg.rows import dict_row

from app.auth import Identity

# Used before ranking in both the offline preview and the provider-backed search.
ACCESS_FILTER = """
    c.status = 'current'
    AND (c.scope = 'public'
         OR (c.tenant_id = %s AND (c.scope = 'tenant'
              OR (c.scope = 'operator' AND %s))))
"""


def access_parameters(identity: Identity | None) -> tuple[str | None, bool]:
    return (identity.tenant_id, identity.role == "operator") if identity else (None, False)



def demo_embedding(text: str) -> list[int]:
    """Hashed word prefixes give reproducible vectors without an external model."""
    values = [0] * 512
    for word in re.findall(r"\w+", text.casefold()):
        if len(word) < 3:
            continue
        digest = hashlib.sha256(word[:5].encode()).digest()
        values[int.from_bytes(digest[:4], "big") % len(values)] += 1
    return values


def preview_sources(query: str, identity: Identity | None = None) -> list[dict]:
    vector = demo_embedding(query)
    if not any(vector):
        return []
    with psycopg.connect(row_factory=dict_row) as conn:
        return conn.execute(
            f"""
            SELECT c.document_id, c.version, c.title, c.body,
                   1 - (c.embedding <=> %s::vector) AS score
            FROM agent.chunks AS c
            WHERE {ACCESS_FILTER}
            ORDER BY score DESC, document_id, chunk_id
            LIMIT 5
            """,
            (str(vector), *access_parameters(identity)),
        ).fetchall()


def semantic_sources(
    vector, index_id: str, identity: Identity | None = None,
) -> list[dict]:
    with psycopg.connect(row_factory=dict_row) as conn:
        return conn.execute(
            f"""
            SELECT c.document_id, c.version, c.chunk_id, c.title, c.body,
                   1 - (v.embedding <=> %s::vector) AS score
            FROM agent.chunks AS c
            JOIN agent.semantic_vectors AS v USING (document_id, version, chunk_id)
            WHERE {ACCESS_FILTER} AND v.index_id = %s
            ORDER BY score DESC, c.document_id, c.chunk_id
            LIMIT 5
            """,
            (str(vector), *access_parameters(identity), index_id),
        ).fetchall()
