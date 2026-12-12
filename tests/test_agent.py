from contextlib import nullcontext
from unittest.mock import MagicMock

import pytest

from app import agent
from app.auth import Identity
from domain.contracts import Account


def decision(name, arguments):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call1", "type": "function", "function": {"name": name, "arguments": arguments}}
    ]}


def test_agent_uses_live_account_result(monkeypatch):
    identity = Identity("alice", "aurora", "user")
    domain = MagicMock()
    domain.account.return_value = Account(
        tenant_id="aurora", name="Aurora", plan="Team", region="eu",
        storage_used_gib=1, storage_limit_gib=500,
    )
    client = MagicMock(return_value=domain)
    monkeypatch.setattr(agent, "DomainClient", client)
    chat = MagicMock()
    chat.choose_tools.side_effect = [decision("get_account", "{}"), {"role": "assistant"}]
    messages = [{"role": "user", "content": "Какой у нас тариф?"}]

    agent.plan_turn(chat, None, identity, messages[0]["content"], messages, lambda _: nullcontext())

    client.assert_called_once_with(identity)
    domain.account.assert_called_once_with()
    assert messages[-1]["tool_call_id"] == "call1"
    assert '"plan": "Team"' in messages[-1]["content"]


@pytest.mark.parametrize(("name", "arguments"), [
    ("get_account", '{"tenant_id":"borealis"}'),
    ("get_service_status", '{"service_id":"unknown"}'),
    ("create_ticket", "{}"),
])
def test_agent_does_not_dispatch_forbidden_or_invalid_calls(monkeypatch, name, arguments):
    client = MagicMock()
    monkeypatch.setattr(agent, "DomainClient", client)
    chat = MagicMock()
    chat.choose_tools.side_effect = [decision(name, arguments), {"role": "assistant"}]
    messages = []
    agent.plan_turn(chat, None, Identity("alice", "aurora", "user"), "test", messages,
                    lambda _: nullcontext())
    client.assert_not_called()
    assert '"error"' in messages[-1]["content"]


@pytest.mark.parametrize(("config", "query"), [("baseline", "А на Business?"),
                                              ("candidate", "Лимит файла на Business?")])
def test_search_config_changes_only_input_text(monkeypatch, config, query):
    embed = MagicMock()
    embed.search_text.side_effect = lambda value: value
    embed.embed.return_value = [[1, 0]]
    identity = Identity("alice", "aurora", "user")
    search = MagicMock(return_value=[])
    monkeypatch.setattr(agent, "semantic_sources", search)
    agent.execute_tool("search_knowledge", '{"query":"Лимит файла на Business?"}', identity,
                       embed, "А на Business?", config)
    embed.embed.assert_called_once_with([query])
    search.assert_called_once_with([1, 0], embed.index_id, identity)


def test_streaming_agent_queries_running_domain_api(monkeypatch):
    import os

    from fastapi.testclient import TestClient

    from app import main

    if not os.getenv("DOMAIN_URL"):
        pytest.skip("requires the Compose domain service")
    chat = MagicMock(index_id="local-chat")
    chat.choose_tools.side_effect = [decision("get_account", "{}"), {"role": "assistant"}]
    chat.stream_answer.return_value = iter(["Текущий тариф: ", "Team."])
    embed = MagicMock(index_id="local-embed")
    monkeypatch.setattr(main.ModelAPI, "from_env", {"CHAT": chat, "EMBED": embed}.get)
    with TestClient(main.api) as client:
        response = client.post(
            "/agent", json={"text": "Какой у нас тариф?"},
            headers={"Authorization": "Bearer " + os.environ["NIMBUS_TOKEN_ALICE"]},
        )
    messages = chat.stream_answer.call_args.args[0]
    assert '"plan": "Team"' in messages[-1]["content"]
    assert 'event: done' in response.text
    assert '"chat_attempts": 3' in response.text
    embed.embed.assert_not_called()


def test_edit_proposal_uses_version_from_own_dialog(monkeypatch):
    from domain.contracts import Proposal, TicketContent

    fixture = {
        "proposal_id": "11111111-1111-1111-1111-111111111111", "version": 3,
        "content": {"service_id": "upload", "subject": "Медленная загрузка", "description": "Все файлы"},
    }
    domain = MagicMock()
    domain.edit.return_value = Proposal(**{**fixture, "version": 4})
    monkeypatch.setattr(agent, "DomainClient", MagicMock(return_value=domain))
    args = ('{"service_id":"upload","subject":"Медленная загрузка",'
            '"description":"Только report.csv","edit_existing":true}')
    result = agent.execute_tool("propose_ticket", args, Identity("alice", "aurora", "user"),
                                None, "Измени черновик", "baseline", draft=fixture)
    proposal_id, payload = domain.edit.call_args.args
    assert str(proposal_id) == fixture["proposal_id"]
    assert payload.version == 3
    assert payload.content == TicketContent(service_id="upload", subject="Медленная загрузка",
                                            description="Только report.csv")
    assert result["version"] == 4
    domain.propose.assert_not_called()
