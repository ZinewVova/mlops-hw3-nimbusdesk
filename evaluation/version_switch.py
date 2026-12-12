"""Demonstrate current-version search on a disposable copy of the corpus."""

import json

import psycopg

from app.search import demo_embedding, semantic_sources
from evaluation.domain_scenarios import web_client
from evaluation.full_scenario import OfflineChat, OfflineEmbed, install_index, parse_events
from evaluation.isolation import isolated_database

QUESTION = "Можно загрузить файл 800 МиБ на Team?"
NEW_LIMIT = "Team: максимальный размер загружаемого файла 768 МиБ."
DOCUMENT = "upload_limits"


def inspect_source(client):
    response = client.post("/preview", json={"text": QUESTION})
    response.raise_for_status()
    events = dict(parse_events(response))
    return {"source": events["source"], "text": events["text"]["text"], "trace_id": events["start"]["trace_id"]}


def main():
    embed = OfflineEmbed()
    with isolated_database() as dbname:
        install_index(dbname, embed.index_id, offline=True)
        with web_client(dbname, "http://127.0.0.1:1", OfflineChat(), embed) as client:
            before = inspect_source(client)
            assert before["source"] == {"id": DOCUMENT, "version": 2}
        vector = demo_embedding("Размер загружаемого файла " + NEW_LIMIT)
        with psycopg.connect(dbname=dbname) as conn:
            conn.execute("UPDATE agent.chunks SET status = 'obsolete' WHERE document_id = %s AND version = 2",
                         (DOCUMENT,))
            conn.execute("""
                INSERT INTO agent.chunks (document_id, version, chunk_id, title, body, scope, status, embedding)
                SELECT document_id, 3, chunk_id, title, %s, scope, 'current', %s::vector
                FROM agent.chunks WHERE document_id = %s AND version = 2
                """, (NEW_LIMIT, str(vector), DOCUMENT))
            conn.execute("INSERT INTO agent.semantic_vectors VALUES (%s, %s, 3, 0, %s::vector)",
                         (embed.index_id, DOCUMENT, str(vector)))
        with web_client(dbname, "http://127.0.0.1:1", OfflineChat(), embed) as client:
            after = inspect_source(client)
            assert after["source"] == {"id": DOCUMENT, "version": 3}
            assert NEW_LIMIT in after["text"]
            retrieved = semantic_sources(demo_embedding(QUESTION), embed.index_id)
            assert [row["version"] for row in retrieved if row["document_id"] == DOCUMENT] == [3]
    print(json.dumps({"before": before, "after": after, "older_vectors_retained": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
