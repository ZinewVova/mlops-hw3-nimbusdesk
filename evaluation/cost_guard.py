"""Conservative per-call spending reservations for the pinned BotHub evaluation models."""
import json
from dataclasses import dataclass, field
from threading import Lock

from app.budget import BudgetExceeded


@dataclass
class CostGuard:
    limit_usd: float
    reserved_usd: float = 0.0
    stopped: bool = False
    _lock: Lock = field(default_factory=Lock, init=False, repr=False)

    def reserve(self, payload, *, input_rate, output_tokens=0, output_rate=0):
        # UTF-8 bytes bound token counts conservatively for these models.
        # Add a margin for provider-side framing and meter at rates above ECO peak.
        units = len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) + 1024
        allowance = (units * input_rate + output_tokens * output_rate) / 1_000_000
        with self._lock:
            if self.reserved_usd + allowance > self.limit_usd:
                self.stopped = True
                raise BudgetExceeded("Evaluation spending reservation exhausted")
            self.reserved_usd += allowance
        return allowance

    def settle(self, allowance, usage, *, input_rate, output_rate=0):
        if not isinstance(usage.get("prompt_tokens"), int):
            return
        token_charge = (usage["prompt_tokens"] * input_rate
                        + usage.get("completion_tokens", 0) * output_rate) / 1_000_000
        reported = usage.get("cost") or 0
        with self._lock:
            self.reserved_usd += max(token_charge, reported) - allowance


class BudgetedAPI:
    def __init__(self, api, guard):
        if api.model not in {"deepseek-v4.1-flash-1017", "qwen3-embedding-8b"}:
            raise ValueError("Evaluation cost reservation only covers the pinned BotHub models")
        if api.base_url.rstrip("/") != "https://openai.bothub.chat/v1":
            raise ValueError("Evaluation cost reservation only covers the configured BotHub host")
        self.api = api
        self.guard = guard
        self.index_id = api.index_id
        self.model = api.model
        self.max_tokens = api.max_tokens
        self.temperature = api.temperature
        self.reasoning_effort = api.reasoning_effort

    def embed(self, texts, *, usage=None, **kwargs):
        allowance = self.guard.reserve(texts, input_rate=0.10)
        metrics = {} if usage is None else usage
        result = self.api.embed(texts, usage=metrics, **kwargs)
        self.guard.settle(allowance, metrics, input_rate=0.10)
        return result

    def search_text(self, query):
        return self.api.search_text(query)

    def choose_tools(self, messages, tools, *, usage=None, **kwargs):
        allowance = self.guard.reserve([messages, tools], input_rate=0.50,
                                       output_tokens=self.api.max_tokens, output_rate=2.0)
        metrics = {} if usage is None else usage
        result = self.api.choose_tools(messages, tools, usage=metrics, **kwargs)
        self.guard.settle(allowance, metrics, input_rate=0.50, output_rate=2.0)
        return result

    def stream_answer(self, messages, *, usage=None, **kwargs):
        allowance = self.guard.reserve(messages, input_rate=0.50,
                                       output_tokens=self.api.max_tokens, output_rate=2.0)
        metrics = {} if usage is None else usage
        yield from self.api.stream_answer(messages, usage=metrics, **kwargs)
        self.guard.settle(allowance, metrics, input_rate=0.50, output_rate=2.0)
