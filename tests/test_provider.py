import httpx
import pytest

from app.provider import ModelAPI


def test_embeddings_preserve_input_order():
    api = ModelAPI("https://test.invalid/v1", "local", "embed-test")

    def respond(request):
        assert request.url.path == "/v1/embeddings"
        return httpx.Response(200, json={"data": [
            {"index": 1, "embedding": [0, 1]},
            {"index": 0, "embedding": [1, 0]},
        ]})

    assert api.embed(["one", "two"], transport=httpx.MockTransport(respond)) == [[1, 0], [0, 1]]


@pytest.mark.parametrize("terminator", ["data: [DONE]\n\n", ""])
def test_chat_yields_text_and_detects_interrupted_stream(terminator):
    api = ModelAPI("https://test.invalid/v1", "local", "chat-test")

    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, text=(
            'data: {"choices":[{"delta":{"content":"Ответ"}}]}\n\n' + terminator
        ))

    stream = api.stream_answer([], transport=httpx.MockTransport(respond))
    assert next(stream) == "Ответ"
    if terminator:
        assert list(stream) == []
    else:
        with pytest.raises(ValueError, match="before"):
            next(stream)


def test_paid_demo_uses_search_results_as_context(monkeypatch):
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from app import main

    embed = MagicMock()
    embed.search_text.return_value = "Instruct: search\nQuery:Лимит Team?"
    embed.embed.return_value = [[0, 1]]
    chat = MagicMock()
    chat.model = "chat-test"
    chat.stream_answer.return_value = iter(["Лимит 1024 МиБ."])
    monkeypatch.setattr(main.ModelAPI, "from_env", {"CHAT": chat, "EMBED": embed}.get)
    db = MagicMock()
    db.__enter__.return_value.execute.return_value.fetchone.return_value = (True,)
    monkeypatch.setattr(main.psycopg, "connect", lambda: db)
    search = MagicMock(return_value=[{"document_id": "upload_limits", "version": 2,
                                     "body": "Team: 1024 МиБ"}])
    monkeypatch.setattr(main, "semantic_sources", search)

    monkeypatch.setenv("NIMBUS_TOKEN_ALICE", "fixture-alice")
    with TestClient(main.api) as client:
        assert client.post("/api-demo", json={"text": "Лимит Team?"}).status_code == 401
        response = client.post(
            "/api-demo", json={"text": "Лимит Team?"},
            headers={"Authorization": "Bearer fixture-alice"},
        )

    embed.embed.assert_called_once_with(["Instruct: search\nQuery:Лимит Team?"], usage={})
    search.assert_called_once_with([0, 1], embed.index_id, main.Identity("alice", "aurora", "user"))
    messages = chat.stream_answer.call_args.args[0]
    assert "upload_limits" in messages[-1]["content"]
    assert "Лимит 1024 МиБ." in response.text
    assert "event: done" in response.text


def test_bothub_shares_url_and_key_between_models(monkeypatch):
    monkeypatch.setenv("BOTHUB_BASE_URL", "https://test.invalid/v1")
    monkeypatch.setenv("BOTHUB_API_KEY", "local-test")
    monkeypatch.setenv("CHAT_MODEL", "chat-test")
    monkeypatch.setenv("EMBED_MODEL", "embed-test")
    chat = ModelAPI.from_env("CHAT")
    embed = ModelAPI.from_env("EMBED")
    assert chat.base_url == embed.base_url == "https://test.invalid/v1"
    assert chat.api_key == embed.api_key == "local-test"
    assert (chat.model, embed.model) == ("chat-test", "embed-test")
    monkeypatch.delenv("BOTHUB_API_KEY")
    assert ModelAPI.from_env("CHAT") is None


def test_deepseek_demo_disables_thinking():
    import json

    api = ModelAPI("https://test.invalid/v1", "local", "deepseek-v4.1-flash-1017")

    def respond(request):
        payload = json.loads(request.content)
        assert payload["thinking"] == {"type": "disabled"}
        assert payload["stream"] is True
        return httpx.Response(200, text="data: [DONE]\n\n")

    assert list(api.stream_answer([], transport=httpx.MockTransport(respond))) == []
