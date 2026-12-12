"""Check actual planning and answer prompts without calling a provider or the DB."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app import main


@pytest.mark.parametrize(("user", "tenant"), [("alice", "aurora"), ("boris", "borealis")])
def test_agent_renders_versioned_prompts(monkeypatch, user, tenant):
    folder = Path(__file__).resolve().parents[1] / "app" / "prompts"
    system, identity, final = (
        (folder / name).read_text(encoding="utf-8").removesuffix("\n")
        for name in ("system.md", "identity.md", "final_answer.md")
    )
    assert identity.count("{tenant_id}") == 1
    assert main.PROMPT_HASH == sha256((system + identity + final).encode()).hexdigest()
    expected = system + "\n\n" + identity.format(tenant_id=tenant)
    seen = []

    def choose(messages, tools, **kwargs):
        # The app replaces the first message before the final call.
        seen.append(messages[0]["content"])
        return {"role": "assistant"}

    chat = MagicMock(index_id="local-chat", model="local", max_tokens=350,
                     temperature=0.2, reasoning_effort="none")
    chat.choose_tools.side_effect = choose
    chat.stream_answer.return_value = iter(["Готово."])
    models = {"CHAT": chat, "EMBED": MagicMock(index_id="local-embed")}
    monkeypatch.setattr(main.ModelAPI, "from_env", models.get)
    monkeypatch.setenv(f"NIMBUS_TOKEN_{user.upper()}", "fixture-" + user)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.delenv("RECOVER_REQUESTS", raising=False)
    with TestClient(main.api) as client:
        response = client.post("/agent", json={"text": "Спасибо!"},
                               headers={"Authorization": "Bearer fixture-" + user})

    assert "event: done" in response.text
    assert seen == [expected]
    answer_messages = chat.stream_answer.call_args.args[0]
    assert answer_messages[0] == {"role": "system", "content": expected + "\n\n" + final}
