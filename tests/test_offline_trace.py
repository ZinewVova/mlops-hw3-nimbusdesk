import json
import sys
from unittest.mock import MagicMock

import pytest

from app import agent
from app.auth import Identity
from evaluation import suite


@pytest.mark.parametrize("problem", [None, "fail", "runner_error", "missing_verdict"])
def test_offline_exit_after_both_attempts(monkeypatch, capsys, problem):
    def attempt(case, config, repeat, providers, offline):
        if config == "baseline":
            if problem == "runner_error":
                raise RuntimeError("scripted failure")
            if problem == "missing_verdict":
                return {}
            if problem:
                return {"verdict": problem}
        return {"verdict": "needs_review"}

    monkeypatch.setattr(suite, "run_attempt", attempt)
    monkeypatch.setattr(sys, "argv", ["suite", "--offline", "--case", "eval-07", "--repeats", "1"])
    if problem:
        with pytest.raises(SystemExit) as error:
            suite.main()
        assert error.value.code == 1
    else:
        suite.main()
    manifest, first, second = map(json.loads, capsys.readouterr().out.splitlines())
    assert manifest["attempts_planned"] == 2
    assert first.get("verdict") == (None if problem == "missing_verdict" else problem or "needs_review")
    assert second["verdict"] == "needs_review"


@pytest.mark.parametrize("role", ["user", "operator"])
def test_trace_uses_access_scope_and_preserves_rank(monkeypatch, role):
    rows = [
        {"document_id": "faq", "version": 2, "chunk_id": chunk, "body": "private", "score": score}
        for chunk, score in [(3, 0.97), (1, 0.8)]
    ]
    monkeypatch.setattr(agent, "semantic_sources", MagicMock(return_value=rows))
    span = MagicMock()
    result = agent.execute_tool("search_knowledge", '{"query":"private"}',
                                Identity("alice", "aurora", role), MagicMock(index_id="test"),
                                "private", "baseline", span)
    attrs = dict(call.args for call in span.set_attribute.call_args_list)
    assert attrs["search.chunk_ids"] == [3, 1]
    assert attrs["search.documents"] == ["faq@2", "faq@2"]
    assert attrs["search.scores"] == [0.97, 0.8]
    assert attrs["search.filter.tenant"] == "own"
    assert attrs["search.filter.status"] == "current"
    assert attrs["search.filter.scopes"] == ["public", "tenant"] + (["operator"] if role == "operator" else [])
    assert not any(value in str(attrs) for value in ("private", "alice", "aurora"))
    assert all("chunk_id" not in row for row in result)
