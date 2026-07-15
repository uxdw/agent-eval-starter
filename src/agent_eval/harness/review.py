"""Accuracy-review pass — LLM-as-verifier guarding LLM-as-generator.

The pattern (from production content pipelines): after generation, a *second*
pass reviews the output and flags issues by severity — Critical (must fix) /
Important (should fix) / Note. Here it ships as deterministic heuristics so it
runs in CI for free; swap `review_case` for a real LLM-judge (a Claude call that
returns the same schema) when you want semantic review of open-ended output.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..agent import AgentResult

Case = dict


@dataclass
class Finding:
    severity: str  # "Critical" | "Important" | "Note"
    message: str


def review_case(res: AgentResult, case: Case) -> list[Finding]:
    out: list[Finding] = []
    if not res.finished:
        out.append(Finding("Critical", "agent did not finish (no final answer)"))
    if not res.schema_ok:
        out.append(Finding("Critical", f"final answer failed schema validation: {res.error}"))
    # citing something it never fetched = ungrounded claim
    ungrounded = [c for c in res.citations if c not in res.fetched_docs]
    if ungrounded:
        out.append(Finding("Critical", f"cites documents it never fetched: {ungrounded}"))
    if not case.get("expect_abstain") and not res.citations and res.answer:
        out.append(Finding("Important", "answered without any citation"))
    if res.guardrail_fired:
        out.append(Finding("Note", f"guardrail rewrote {len(res.guardrail_fired)} banned phrase(s)"))
    return out
