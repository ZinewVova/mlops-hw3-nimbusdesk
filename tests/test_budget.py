from unittest.mock import MagicMock

import httpx
import pytest

from app import budget


def provider_error(code):
    request = httpx.Request("POST", "https://test.invalid")
    return httpx.HTTPStatusError("temporary", request=request,
                                 response=httpx.Response(code, request=request))


def test_throttled_read_can_retry_once(monkeypatch):
    monkeypatch.setattr(budget, "sleep", lambda _: None)
    run = budget.TurnBudget()
    provider = MagicMock()
    provider.choose_tools.side_effect = [provider_error(429), {"role": "assistant"}]
    model = budget.MeteredModel(provider, run)
    assert model.choose_tools([], []) == {"role": "assistant"}
    assert run.calls == 2
    assert run.retries == 1


def test_stream_never_retries_after_text():
    run = budget.TurnBudget()
    provider = MagicMock()

    def partial(*args, **kwargs):
        yield "partial"
        raise provider_error(503)

    provider.stream_answer.side_effect = partial
    stream = budget.MeteredModel(provider, run).stream_answer([], usage={})
    assert next(stream) == "partial"
    with pytest.raises(httpx.HTTPStatusError):
        next(stream)
    assert run.calls == 1
    assert run.retries == 0
