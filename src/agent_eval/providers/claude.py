"""Anthropic Claude adapter (optional: `pip install 'agent-eval-starter[claude]'`).

Thin on purpose — it maps the starter's message list to the Messages API and
reports real token usage, so tracing/cost work identically to the mock.
"""
from __future__ import annotations

from .base import LLMResponse, Message, Provider

# Verify against current model ids/pricing before relying on this default.
DEFAULT_MODEL = "claude-haiku-4-5-20251001"


class ClaudeProvider(Provider):
    name = "claude"

    def __init__(self, model: str = DEFAULT_MODEL):
        super().__init__(model=model if model and model != "mock-1" else DEFAULT_MODEL)
        try:
            import anthropic  # noqa: F401
        except ImportError as e:
            raise RuntimeError("Claude provider needs the anthropic SDK: "
                               "pip install 'agent-eval-starter[claude]'") from e
        self._anthropic = anthropic
        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

    def complete(self, system: str, messages: list[Message]) -> LLMResponse:
        conv = []
        for m in messages:
            role = "assistant" if m.get("role") == "assistant" else "user"
            content = m["content"] if m.get("role") != "tool" else f"OBSERVATION: {m['content']}"
            conv.append({"role": role, "content": content})
        resp = self._client.messages.create(
            model=self.model, system=system, max_tokens=1024, messages=conv,
        )
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        u = getattr(resp, "usage", None)
        return LLMResponse(
            text=text, model=self.model,
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
        )
