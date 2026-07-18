"""Local Ollama adapter (stdlib only — no extra deps).

Mirrors a real local pipeline's call shape and, crucially, captures Ollama's
`prompt_eval_count` / `eval_count` — the token counts most code throws away — so
local runs get the same cost/latency scorecard as hosted ones.
"""
from __future__ import annotations

import json
import os
import urllib.request

from .base import LLMResponse, Message, Provider

DEFAULT_MODEL = "qwen2.5:14b"


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(self, model: str = DEFAULT_MODEL, host: str | None = None):
        super().__init__(model=model if model and model != "mock-1" else DEFAULT_MODEL)
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    def complete(self, system: str, messages: list[Message]) -> LLMResponse:
        convo = "\n".join(f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in messages)
        payload = {
            "model": self.model, "system": system, "prompt": convo,
            "stream": False, "format": "json", "options": {"temperature": 0},
        }
        req = urllib.request.Request(
            self.host + "/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read().decode("utf-8"))
        return LLMResponse(
            text=data.get("response", ""), model=self.model,
            input_tokens=int(data.get("prompt_eval_count", 0) or 0),
            output_tokens=int(data.get("eval_count", 0) or 0),
        )
