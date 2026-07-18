"""Deterministic output guardrail — a banned-phrase post-filter.

The lesson worth stealing from production: prompt-level 'don't say X' is
unreliable, so a deterministic post-filter is the dependable fallback. This strips
common LLM tells and em-dashes, then re-capitalises any sentence left lowercase.
Returns the cleaned text plus which patterns fired (surfaced as a span event and
an eval signal).
"""
from __future__ import annotations

import re

# (pattern, replacement) — generic, not tuned to any product's voice.
BANNED: list[tuple[str, str]] = [
    (r"\bMoreover,\s*", ""),
    (r"\bFurthermore,\s*", ""),
    (r"\bIt'?s important to note that\s*", ""),
    (r"\bIn conclusion,\s*", ""),
    (r"\bIn summary,\s*", ""),
    (r"\bAs an AI language model,?\s*", ""),
    (r"\s*—\s*", ", "),  # em-dash -> comma
]


def apply_guardrails(text: str) -> tuple[str, list[str]]:
    fired: list[str] = []
    out = text
    for pat, repl in BANNED:
        if re.search(pat, out):
            fired.append(pat)
            out = re.sub(pat, repl, out)
    out = _recapitalise(out)
    return out, fired


def _recapitalise(text: str) -> str:
    def up(m: re.Match) -> str:
        return m.group(0).upper()
    # capitalise first letter, and first letter after . ! ?
    text = re.sub(r"^\s*[a-z]", up, text)
    text = re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return text
