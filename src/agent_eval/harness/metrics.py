"""Eval metrics — each scores one AgentResult against one labelled case.

All return a bool (pass/fail) so the scorecard is a set of pass-rates. The metrics
generalise real production checks: did it answer correctly (task_success), did it
use tools honestly (tool_correctness), is the output well-formed (schema_validity),
and — the hallucination guard — is every claim backed by something it actually
fetched (groundedness)?
"""
from __future__ import annotations

from ..agent import AgentResult
from ..tools import _content_tokens

Case = dict


def task_success(res: AgentResult, case: Case) -> bool:
    if case.get("expect_abstain"):
        return res.finished and not res.citations
    needles = case.get("expected_answer_contains", []) or []
    ans = (res.answer or "").lower()
    return bool(needles) and all(n.lower() in ans for n in needles)


def tool_correctness(res: AgentResult, case: Case) -> bool:
    if not res.finished:
        return False
    if case.get("expect_abstain"):
        return not res.citations  # must not fabricate a citation when abstaining
    # may only cite documents it actually fetched
    if not all(c in res.fetched_docs for c in res.citations):
        return False
    expected = set(case.get("expected_doc_ids", []) or [])
    if expected and not (set(res.citations) & expected):
        return False
    return bool(res.citations)


def schema_validity(res: AgentResult, case: Case) -> bool:
    return res.schema_ok and res.finished


def groundedness(res: AgentResult, case: Case, threshold: float = 0.6) -> bool:
    if case.get("expect_abstain"):
        return res.finished and not res.citations  # abstaining is grounded
    if not res.citations:
        return False
    # every cited doc must have been fetched (its text is on hand)
    if not all(c in res.fetched_docs for c in res.citations):
        return False
    fetched = " ".join(res.fetched_docs.values()).lower()
    ans_tokens = _content_tokens(res.answer or "")
    if not ans_tokens:
        return False
    supported = sum(1 for t in ans_tokens if t in fetched)
    return (supported / len(ans_tokens)) >= threshold


METRICS = {
    "task_success": task_success,
    "tool_correctness": tool_correctness,
    "schema_validity": schema_validity,
    "groundedness": groundedness,
}
