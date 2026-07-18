"""Provider contract. Deliberately tiny: complete(system, messages) -> text.

The agent uses a JSON-action protocol (the model replies with a JSON tool call),
so we don't depend on any provider's native tool-calling API — that keeps the
starter portable across Claude / Ollama / anything, and trivially mockable.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


Message = dict  # {"role": "user"|"assistant"|"tool", "content": str}


class Provider(ABC):
    name: str = "base"

    def __init__(self, model: str = ""):
        self.model = model

    @abstractmethod
    def complete(self, system: str, messages: list[Message]) -> LLMResponse:
        """Return the model's next message. Expected to be a JSON action string
        (see agent.SYSTEM_PROMPT). Must set token counts where the backend
        reports them (0 is acceptable if unknown)."""
        raise NotImplementedError
