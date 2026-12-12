"""Bound the provider calls and expose measurements for one agent turn."""
import json
import os
from contextlib import contextmanager, nullcontext
from threading import BoundedSemaphore
from time import monotonic, sleep

import httpx

PROVIDER_SLOTS = BoundedSemaphore(int(os.getenv("AGENT_PROVIDER_CONCURRENCY", "4")))


class BudgetExceeded(ValueError):
    pass


class TurnBudget:
    def __init__(self):
        self.deadline = monotonic() + float(os.getenv("AGENT_TIMEOUT_SECONDS", "60"))
        self.calls = 0
        self.input_bytes = 0
        self.usage = []
        self.retries = 0
        self.slot_wait_seconds = 0.0

    def remaining(self):
        left = self.deadline - monotonic()
        if left <= 0:
            raise BudgetExceeded("Agent deadline exceeded")
        return left

    @contextmanager
    def reserve(self, request, *, chat):
        size = len(json.dumps(request, ensure_ascii=False).encode("utf-8"))
        # A conservative UTF-8 size guard. Provider usage is recorded separately.
        if size > 32000 or self.input_bytes + size > 64000:
            raise BudgetExceeded("Agent input budget exceeded")
        if chat and self.calls >= 5:
            raise BudgetExceeded("Chat call budget exceeded")
        waiting_since = monotonic()
        acquired = PROVIDER_SLOTS.acquire(timeout=self.remaining())
        self.slot_wait_seconds += monotonic() - waiting_since
        if not acquired:
            raise BudgetExceeded("Provider concurrency slot unavailable")
        try:
            self.input_bytes += size
            self.calls += int(chat)
            yield min(30.0, self.remaining())
        finally:
            PROVIDER_SLOTS.release()

    def retry(self, error):
        if self.retries:
            return False
        delay = 0.25
        if isinstance(error, httpx.HTTPStatusError):
            if error.response.status_code != 429 and error.response.status_code < 500:
                return False
            try:
                delay = max(delay, float(error.response.headers.get("Retry-After", "0")))
            except ValueError:
                return False
        if delay >= self.remaining():
            return False
        self.retries += 1
        sleep(delay)
        return True


class MeteredModel:
    def __init__(self, provider, budget, trace=None):
        self.provider = provider
        self.budget = budget
        self.index_id = provider.index_id
        self.trace = trace

    def search_text(self, query):
        return self.provider.search_text(query)

    @contextmanager
    def provider_span(self, kind, usage):
        scope = self.trace(f"model.{kind}") if self.trace else nullcontext()
        with scope as span:
            if span is None:
                yield span
                return
            span.set_attribute("model.name", getattr(self.provider, "model", self.index_id))
            span.set_attribute("model.retry", self.budget.retries)
            if kind != "embedding":
                for name in ("max_tokens", "temperature", "reasoning_effort"):
                    value = getattr(self.provider, name, None)
                    if value is not None:
                        span.set_attribute(f"model.{name}", value)
            try:
                yield span
            finally:
                for field_name in ("prompt_tokens", "completion_tokens", "cost"):
                    if usage.get(field_name) is not None:
                        span.set_attribute(f"model.{field_name}", usage[field_name])
                span.set_attribute("model.cost_reported", usage.get("cost") is not None)

    def _read(self, kind, request, operation):
        while True:
            usage = {}
            try:
                with self.budget.reserve(request, chat=kind == "plan") as timeout:
                    with self.provider_span(kind, usage):
                        result = operation(usage, timeout)
                self.budget.usage.append({"operation": kind, **usage})
                return result
            except (httpx.HTTPStatusError, httpx.TimeoutException) as error:
                if not self.budget.retry(error):
                    raise

    def embed(self, texts):
        return self._read("embedding", texts, lambda usage, timeout:
                          self.provider.embed(texts, usage=usage, timeout=timeout))

    def choose_tools(self, messages, tools):
        return self._read("plan", [messages, tools], lambda usage, timeout:
                          self.provider.choose_tools(messages, tools, usage=usage, timeout=timeout))

    def stream_answer(self, messages, *, usage):
        sent = False
        while True:
            try:
                with self.budget.reserve(messages, chat=True) as timeout:
                    with self.provider_span("stream", usage) as span:
                        streaming_started = monotonic()
                        for fragment in self.provider.stream_answer(messages, usage=usage, timeout=timeout):
                            self.budget.remaining()
                            if not sent and span is not None:
                                span.set_attribute("model.ttft_ms", (monotonic() - streaming_started) * 1000)
                            sent = True
                            yield fragment
                return
            except (httpx.HTTPStatusError, httpx.TimeoutException) as error:
                if sent or not self.budget.retry(error):
                    raise
