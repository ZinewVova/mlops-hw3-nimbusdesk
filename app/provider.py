"""HTTP adapter for providers with compatible chat and embedding endpoints."""
import json
import os
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class ModelAPI:
    base_url: str
    api_key: str
    model: str
    reasoning_effort: str = "none"
    max_tokens: int = 350
    temperature: float | None = 0.2
    dimensions: int | None = None
    query_instruction: str = ""

    def __post_init__(self):
        if self.reasoning_effort not in {"none", "low", "high", "max"}:
            raise ValueError("REASONING_EFFORT must be none, low, high or max")
        if self.max_tokens < 1 or self.dimensions is not None and self.dimensions < 1:
            raise ValueError("Token cap and configured embedding dimensions must be positive")
        if self.temperature is not None and not 0 <= self.temperature <= 2:
            raise ValueError("CHAT_TEMPERATURE must be between 0 and 2")

    @classmethod
    def from_env(cls, kind: str):
        values = [
            os.getenv("BOTHUB_BASE_URL"),
            os.getenv("BOTHUB_API_KEY"),
            os.getenv(f"{kind}_MODEL"),
        ]
        if not all(values):
            return None
        if kind == "CHAT":
            temperature = os.getenv("CHAT_TEMPERATURE", "0.2")
            return cls(
                *values,
                reasoning_effort=os.getenv("REASONING_EFFORT", "none"),
                max_tokens=int(os.getenv("CHAT_MAX_TOKENS", "350")),
                temperature=float(temperature) if temperature else None,
            )
        dimensions = os.getenv("EMBED_DIMENSIONS")
        return cls(
            *values,
            dimensions=int(dimensions) if dimensions else None,
            query_instruction=os.getenv("EMBED_QUERY_INSTRUCTION", ""),
        )

    @property
    def index_id(self):
        identity = self.base_url.rstrip("/") + "|" + self.model
        return f"{identity}|dimensions={self.dimensions}" if self.dimensions else identity

    def search_text(self, query: str) -> str:
        if self.query_instruction:
            return f"Instruct: {self.query_instruction}\nQuery:{query}"
        return query

    def client(self, *, timeout=30, **kwargs):
        return httpx.Client(
            base_url=self.base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=timeout,
            **kwargs,
        )

    def embed(self, texts, *, usage=None, **kwargs):
        payload = {"model": self.model, "input": texts}
        if self.dimensions:
            payload["dimensions"] = self.dimensions
        with self.client(**kwargs) as client:
            response = client.post("embeddings", json=payload)
            response.raise_for_status()
        body = response.json()
        if usage is not None:
            usage.update(body.get("usage") or {})
        items = sorted(body["data"], key=lambda item: item["index"])
        if [item["index"] for item in items] != list(range(len(texts))):
            raise ValueError("Provider returned unexpected embedding indices")
        vectors = [item["embedding"] for item in items]
        if self.dimensions and any(len(vector) != self.dimensions for vector in vectors):
            raise ValueError("Provider did not return the requested embedding dimensions")
        return vectors

    def chat_payload(self, messages):
        payload = {"model": self.model, "messages": messages,
                   "max_tokens": self.max_tokens}
        if self.model.startswith("deepseek-"):
            thinking = self.reasoning_effort != "none"
            payload["thinking"] = {"type": "enabled" if thinking else "disabled"}
            if thinking:
                payload["reasoning_effort"] = self.reasoning_effort
            elif self.temperature is not None:
                payload["temperature"] = self.temperature
        elif self.temperature is not None:
            payload["temperature"] = self.temperature
        return payload

    def choose_tools(self, messages, tools, *, usage=None, **kwargs):
        with self.client(**kwargs) as client:
            response = client.post("chat/completions", json={
                **self.chat_payload(messages), "tools": tools, "stream": False,
            })
            response.raise_for_status()
        body = response.json()
        if usage is not None:
            usage.update(body.get("usage") or {})
        message = body["choices"][0]["message"]
        return {"role": "assistant", **{
            key: message[key] for key in ("content", "tool_calls", "reasoning_content")
            if key in message
        }}

    def stream_answer(self, messages, *, usage=None, **kwargs):
        payload = {**self.chat_payload(messages), "stream": True}
        if usage is not None:
            payload["stream_options"] = {"include_usage": True}
        with self.client(**kwargs) as client, client.stream(
            "POST", "chat/completions",
            json=payload,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    return
                packet = json.loads(data)
                if "error" in packet:
                    raise ValueError("Provider sent a streaming error")
                if usage is not None and packet.get("usage"):
                    usage.update(packet["usage"])
                for choice in packet.get("choices", []):
                    text = choice["delta"].get("content")
                    if text:
                        yield text
            raise ValueError("Provider stream ended before [DONE]")
