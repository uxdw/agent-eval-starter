"""Token -> cost estimation.

MODELED prices (USD per 1M tokens: input, output). These are placeholders for a
worked example — VERIFY against the provider's current pricing before quoting any
number in a write-up. `mock` is free; the point is the plumbing, not the figure.
"""
from __future__ import annotations

PRICES: dict[str, tuple[float, float]] = {
    "mock-1": (0.0, 0.0),
    # examples — update to current list prices before relying on them:
    "claude-haiku-4-5": (0.80, 4.00),
    "claude-sonnet-4-5": (3.00, 15.00),
}


def est_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return round((tokens_in / 1_000_000) * pin + (tokens_out / 1_000_000) * pout, 6)
