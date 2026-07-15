"""Pluggable LLM providers. `mock` is deterministic (no keys, no network) so the
whole starter runs and evaluates in CI for free; `claude`/`ollama` are thin real
adapters. All return a uniform LLMResponse so tracing/metrics are backend-agnostic.
"""
from __future__ import annotations

from .base import LLMResponse, Provider


def get_provider(name: str, model: str) -> Provider:
    name = (name or "mock").lower()
    if name == "mock":
        from .mock import MockProvider
        return MockProvider(model=model)
    if name == "claude":
        from .claude import ClaudeProvider
        return ClaudeProvider(model=model)
    if name == "ollama":
        from .ollama import OllamaProvider
        return OllamaProvider(model=model)
    raise ValueError(f"unknown provider: {name!r} (expected mock|claude|ollama)")


__all__ = ["Provider", "LLMResponse", "get_provider"]
