"""Explicitly build the paid documentation index for the API demo."""
import argparse

import psycopg

from app.provider import ModelAPI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-restricted", action="store_true",
                        help="Send synthetic organization and operator documents to the provider")
    args = parser.parse_args()
    provider = ModelAPI.from_env("EMBED")
    if provider is None:
        raise SystemExit("Set BOTHUB_BASE_URL, BOTHUB_API_KEY and EMBED_MODEL first")

    with psycopg.connect() as conn:
        rows = conn.execute(
            """
            SELECT document_id, version, chunk_id, title, body
            FROM agent.chunks AS c
            WHERE c.status = 'current' AND (%s OR c.scope = 'public')
              AND NOT EXISTS (
                  SELECT FROM agent.semantic_vectors AS v
                  WHERE v.index_id = %s
                    AND (v.document_id, v.version, v.chunk_id)
                      = (c.document_id, c.version, c.chunk_id)
              )
            ORDER BY document_id, version, chunk_id
            """, (args.include_restricted, provider.index_id),
        ).fetchall()
        if rows:
            usage = {}
            vectors = provider.embed([f"{title}\n{body}" for _, _, _, title, body in rows], usage=usage)
            print(f"Dimensions: {len(vectors[0])}; tokens: {usage}")
            with conn.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO agent.semantic_vectors VALUES (%s, %s, %s, %s, %s::vector)
                    ON CONFLICT DO NOTHING
                    """,
                    [(provider.index_id, *row[:3], str(vector))
                     for row, vector in zip(rows, vectors, strict=True)],
                )
    print(f"Indexed {len(rows)} current chunks")


if __name__ == "__main__":
    main()
