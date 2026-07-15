"""The eval harness itself is tested: it produces all metrics, and a seeded
grounding regression is actually caught (the core promise of the repo)."""
import os

from agent_eval.harness.metrics import METRICS
from agent_eval.harness.runner import evaluate


def test_scorecard_has_all_metrics_and_sane_rates():
    card = evaluate()
    assert card["cases"] == 20
    for m in METRICS:
        assert m in card["metrics"]
        assert 0.0 <= card["metrics"][m] <= 1.0
    assert card["metrics"]["groundedness"] == 1.0  # baseline agent is fully grounded


def test_grounding_regression_is_detected(monkeypatch):
    monkeypatch.setenv("AES_DISABLE_FETCH", "1")
    card = evaluate()
    assert card["disable_fetch"] is True
    # the whole point: killing grounding tanks these
    assert card["metrics"]["groundedness"] < 0.5
    assert card["metrics"]["tool_correctness"] < 0.5
