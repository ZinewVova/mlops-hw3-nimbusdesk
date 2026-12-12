from unittest.mock import Mock

import pytest

from app.budget import BudgetExceeded
from app.provider import ModelAPI
from evaluation.cost_guard import BudgetedAPI, CostGuard


def test_budgeted_embeddings_reserve_and_report_usage(monkeypatch):
    model = ModelAPI("https://openai.bothub.chat/v1", "test", "qwen3-embedding-8b")

    def embed(texts, *, usage, timeout):
        assert texts == ["test"]
        assert timeout == 10
        usage["prompt_tokens"] = 5
        return [[1, 0]]

    provider = Mock(side_effect=embed)
    monkeypatch.setattr(ModelAPI, "embed", provider)
    guard = CostGuard(0.001)
    api = BudgetedAPI(model, guard)
    usage = {}
    assert api.embed(["test"], usage=usage, timeout=10) == [[1, 0]]
    assert usage == {"prompt_tokens": 5}
    assert guard.reserved_usd == pytest.approx(0.0000005)

    guard.limit_usd = guard.reserved_usd
    with pytest.raises(BudgetExceeded):
        api.embed(["test"], timeout=10)
    provider.assert_called_once()
