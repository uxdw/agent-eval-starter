"""Eval runner — the headline: evals as a CI gate.

Runs every labelled case through the agent, scores the metrics, writes a
scorecard (JSON + Markdown), and compares against a committed baseline. If any
metric regresses, it exits non-zero — so a PR that makes the agent worse fails
the build, exactly like a broken unit test.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..agent import run_agent
from ..config import REPO_ROOT, load_settings
from ..providers import get_provider
from ..tools import Tools
from ..tracing import setup_tracing
from .metrics import METRICS

EPS = 1e-9


def _load_cases(path: Path) -> list[dict]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def evaluate() -> dict:
    """Run the suite and return the scorecard dict (no side effects on disk)."""
    settings = load_settings()
    setup_tracing(console=False)
    provider = get_provider(settings.provider, settings.model)
    tools = Tools(settings.corpus_path, top_k=settings.search_top_k,
                  enable_fetch=not settings.disable_fetch)
    cases = _load_cases(settings.dataset_path)

    per_metric = {m: 0 for m in METRICS}
    failures: list[dict] = []
    cost = tin = tout = 0
    lat_total = 0.0

    for case in cases:
        res = run_agent(case["question"], provider, tools, max_steps=settings.max_steps)
        scores = {m: bool(fn(res, case)) for m, fn in METRICS.items()}
        for m, ok in scores.items():
            per_metric[m] += int(ok)
        cost += res.cost_usd
        tin += res.input_tokens
        tout += res.output_tokens
        lat_total += res.latency_ms
        if not all(scores.values()):
            failures.append({"id": case["id"], "failed": [m for m, ok in scores.items() if not ok],
                             "answer": res.answer[:120]})

    n = max(1, len(cases))
    metrics = {m: round(per_metric[m] / n, 4) for m in METRICS}
    return {
        "provider": settings.provider,
        "model": settings.model,
        "disable_fetch": settings.disable_fetch,
        "cases": len(cases),
        "metrics": metrics,
        "totals": {
            "tokens_in": tin, "tokens_out": tout,
            "cost_usd": round(cost, 6), "avg_latency_ms": round(lat_total / n, 2),
        },
        "failures": failures,
    }


def _write_scorecard(card: dict) -> None:
    (REPO_ROOT / "scorecard.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    m = card["metrics"]
    lines = ["# Eval scorecard", "",
             f"- provider: `{card['provider']}` model: `{card['model']}` "
             f"{'(grounding disabled)' if card['disable_fetch'] else ''}",
             f"- cases: {card['cases']}  |  cost: ${card['totals']['cost_usd']}  |  "
             f"avg latency: {card['totals']['avg_latency_ms']} ms", "",
             "| metric | pass-rate |", "|---|---|"]
    lines += [f"| {k} | {v:.2%} |" for k, v in m.items()]
    if card["failures"]:
        lines += ["", "## Failures", ""]
        lines += [f"- `{f['id']}` — failed {f['failed']}" for f in card["failures"]]
    (REPO_ROOT / "scorecard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_eval() -> int:
    settings = load_settings()
    card = evaluate()
    _write_scorecard(card)

    baseline_path = settings.baseline_path
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None

    print(f"\nEval scorecard — provider={card['provider']} model={card['model']}"
          f"{' [grounding DISABLED]' if card['disable_fetch'] else ''}  ({card['cases']} cases)")
    header = f"{'metric':<20}{'rate':>8}{'baseline':>10}{'delta':>9}"
    print(header)
    print("-" * len(header))
    regressed: list[str] = []
    for m, rate in card["metrics"].items():
        base = baseline["metrics"].get(m) if baseline else None
        delta = "" if base is None else f"{rate - base:+.2%}"
        base_s = "" if base is None else f"{base:.2%}"
        flag = ""
        if base is not None and rate < base - EPS:
            regressed.append(m)
            flag = "  <-- REGRESSION"
        print(f"{m:<20}{rate:>8.2%}{base_s:>10}{delta:>9}{flag}")
    print("-" * len(header))
    print(f"tokens in/out: {card['totals']['tokens_in']}/{card['totals']['tokens_out']}  |  "
          f"cost: ${card['totals']['cost_usd']}  |  avg latency: {card['totals']['avg_latency_ms']} ms")

    if baseline is None:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps({"metrics": card["metrics"]}, indent=2), encoding="utf-8")
        print(f"\nNo baseline found — wrote one to {baseline_path.relative_to(REPO_ROOT)}. "
              f"Commit it; future runs gate against it.")
        return 0

    if regressed:
        print(f"\nFAIL: {len(regressed)} metric(s) regressed vs baseline: {', '.join(regressed)}")
        return 1
    print("\nPASS: no regressions vs baseline.")
    return 0
