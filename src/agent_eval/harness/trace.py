"""Roll a run's OpenTelemetry spans into a cost/latency/token scorecard.

Demonstrates the payoff of standardising on OTel: the same spans that give you a
trace tree also aggregate into per-operation cost and latency — no bespoke
metrics plumbing, no vendor SDK.
"""
from __future__ import annotations

from ..agent import run_agent
from ..config import load_settings
from ..providers import get_provider
from ..tools import Tools
from ..tracing import flush, memory_exporter, reset_memory, setup_tracing


def trace_scorecard(question: str = "What is OpenTelemetry and why use it?") -> int:
    settings = load_settings()
    setup_tracing(console=False)
    reset_memory()
    provider = get_provider(settings.provider, settings.model)
    tools = Tools(settings.corpus_path, top_k=settings.search_top_k,
                  enable_fetch=not settings.disable_fetch)

    res = run_agent(question, provider, tools, max_steps=settings.max_steps)
    flush()
    spans = memory_exporter().get_finished_spans()

    agg: dict[str, dict] = {}
    for s in spans:
        a = agg.setdefault(s.name, {"count": 0, "lat": 0.0, "tok_in": 0, "tok_out": 0, "cost": 0.0})
        a["count"] += 1
        attrs = dict(s.attributes or {})
        a["lat"] += float(attrs.get("llm.latency_ms", attrs.get("tool.latency_ms", 0)) or 0)
        a["tok_in"] += int(attrs.get("llm.input_tokens", 0) or 0)
        a["tok_out"] += int(attrs.get("llm.output_tokens", 0) or 0)
        a["cost"] += float(attrs.get("llm.cost_usd", 0) or 0)

    print(f"\nSpan roll-up for: {question!r}")
    print(f"answer: {res.answer[:100]}")
    header = f"{'span':<14}{'count':>6}{'tok_in':>9}{'tok_out':>9}{'cost$':>10}{'lat_ms':>9}"
    print(header)
    print("-" * len(header))
    for name, a in sorted(agg.items()):
        print(f"{name:<14}{a['count']:>6}{a['tok_in']:>9}{a['tok_out']:>9}{a['cost']:>10.6f}{a['lat']:>9.1f}")
    print("-" * len(header))
    print(f"{'TOTAL':<14}{'':>6}{res.input_tokens:>9}{res.output_tokens:>9}"
          f"{res.cost_usd:>10.6f}{res.latency_ms:>9.1f}")
    return 0
