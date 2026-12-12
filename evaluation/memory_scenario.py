"""Verify the agent actually receives only the active facts of the requesting user."""
import json

from evaluation.domain_scenarios import ask, headers, web_client
from evaluation.isolation import isolated_database


class FixtureEmbedder:
    index_id = "fixture-memory-vectors"

    def embed(self, texts, **kwargs):
        return [[1, 0] for _ in texts]


class ReadMemoryChat:
    index_id = "fixture-memory-chat"

    def choose_tools(self, messages, tools, **kwargs):
        return {"role": "assistant"}

    def stream_answer(self, messages, **kwargs):
        facts = [
            fact for item in messages
            if item["role"] == "system" and item["content"].startswith("Предпочтения пользователя.")
            for fact in json.loads(item["content"].split(": ", 1)[1])
        ]
        yield "; ".join(facts) if facts else "В памяти нет предпочтений."


def answer(client, user):
    return ask(client, user, "Какая у меня предпочитаемая ОС?")[1]["answer"]


def main():
    embed, chat = FixtureEmbedder(), ReadMemoryChat()
    with isolated_database() as dbname:
        with web_client(dbname, "http://127.0.0.1:1", chat, embed) as client:
            saved = client.post("/memory", headers=headers("alice"), json={"fact": "Предпочитаю Linux"})
            saved.raise_for_status()
            path = "/memory/" + saved.json()["memory_id"]

        with web_client(dbname, "http://127.0.0.1:1", ReadMemoryChat(), embed) as client:
            persisted = answer(client, "alice")
            cross_user = answer(client, "anton")
            assert persisted == "Предпочитаю Linux"
            assert cross_user == "В памяти нет предпочтений."
            blocked = client.put(path, headers=headers("anton"),
                                 json={"fact": "Предпочитаю Fedora", "version": 1})
            assert blocked.status_code == 404
            updated = client.put(path, headers=headers("alice"),
                                 json={"fact": "Предпочитаю Fedora", "version": 1})
            updated.raise_for_status()
            revised = answer(client, "alice")
            assert revised == "Предпочитаю Fedora"
            deleted = client.delete(path, headers=headers("alice"), params={"version": updated.json()["version"]})
            assert deleted.status_code == 204
            after_delete = answer(client, "alice")
            assert after_delete == "В памяти нет предпочтений."

    print(json.dumps({"scenario": "memory_lifecycle", "model_mode": "scripted",
                      "persisted_across_sessions": persisted, "other_user": cross_user,
                      "other_user_update_http_status": blocked.status_code, "updated": revised,
                      "after_delete": after_delete, "passed": True}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
