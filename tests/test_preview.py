from fastapi.testclient import TestClient

from app import main
from app.search import demo_embedding


def test_preview_links_text_to_version(monkeypatch):
    def lookup(query, identity):
        assert query == "правило"
        return [dict(document_id="manual", version=2, body="Текст правила", score=1.0)]
    monkeypatch.setattr(main, "preview_sources", lookup)
    with TestClient(main.api) as client:
        response = client.post("/preview", json={"text": "правило"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert [line for line in response.text.splitlines() if line.startswith("event:")] == [
        "event: start", "event: source", "event: text", "event: done"
    ]
    assert '"version": 2' in response.text
    assert "Текст правила" in response.text


def test_no_matches(monkeypatch):
    monkeypatch.setattr(main, "preview_sources", lambda query, identity: [])
    with TestClient(main.api) as client:
        response = client.post("/preview", json={"text": "123"})
        assert "event: source" not in response.text
        assert "Совпадений" in response.text
        assert client.post("/preview", json={"text": " "}).status_code == 422


def test_offline_embedding():
    assert demo_embedding("ФАЙЛЫ") == demo_embedding("файлы")
    assert any(demo_embedding("документ"))
    assert not any(demo_embedding("?"))


def test_preview_uses_server_identity_and_rejects_overrides(monkeypatch):
    from app.auth import Identity

    seen = []

    def lookup(query, identity):
        seen.append(identity)
        return []

    monkeypatch.setattr(main, "preview_sources", lookup)
    monkeypatch.setenv("NIMBUS_TOKEN_BORIS", "test-boris")
    headers = {"Authorization": "Bearer test-boris"}
    with TestClient(main.api) as client:
        assert client.post("/preview", json={"text": "правило"}, headers=headers).status_code == 200
        assert client.post("/preview", json={"text": "правило", "tenant_id": "aurora"},
                           headers=headers).status_code == 422
        assert client.post("/preview", json={"text": "правило"},
                           headers={"Authorization": "Bearer unknown"}).status_code == 401
    assert seen == [Identity("boris", "borealis", "user")]
