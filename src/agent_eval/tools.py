"""Three tools: search / fetch / finish.

- search: keyword-overlap retrieval over a small local corpus (deterministic,
  offline). Returns scored hits so the agent can decide to abstain.
- fetch: return a document's full text for grounding.
- finish: the terminal, schema-validated tool (pydantic) — the agent must emit a
  well-formed answer + citations or it fails the schema-validity metric.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from pydantic import BaseModel, Field

_WORD = re.compile(r"[a-z0-9]+")

# Common words that must not create spurious matches (so a genuinely unanswerable
# query retrieves nothing and the agent abstains instead of grabbing a stray doc).
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "was", "were", "be", "by", "with", "as", "at", "it", "its", "this", "that",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "do", "does", "did", "can", "could", "will", "would", "about", "from", "into",
}


def _tokens(s: str) -> list[str]:
    return _WORD.findall(s.lower())


def _content_tokens(s: str) -> list[str]:
    return [t for t in _tokens(s) if t not in _STOP]


class FinalAnswer(BaseModel):
    answer: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)


class Tools:
    """Holds the corpus and exposes the three tools. `enable_fetch=False` seeds a
    grounding regression for the demo."""

    def __init__(self, corpus_path: Path, top_k: int = 3, enable_fetch: bool = True):
        self.docs: list[dict] = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
        self.by_id = {d["id"]: d for d in self.docs}
        self.top_k = top_k
        self.enable_fetch = enable_fetch

    # -- search ------------------------------------------------------------
    def search(self, query: str) -> list[dict]:
        q = set(_content_tokens(query))
        scored = []
        for d in self.docs:
            dt = _tokens(d["title"] + " " + d["text"])
            if not dt:
                continue
            overlap = sum(1 for t in dt if t in q)
            score = overlap / math.sqrt(len(set(dt)))  # length-normalised overlap
            if score > 0:
                snippet = d["text"][:160].strip()
                scored.append({"doc_id": d["id"], "score": round(score, 4), "snippet": snippet})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[: self.top_k]

    # -- fetch -------------------------------------------------------------
    def fetch(self, doc_id: str) -> dict:
        if not self.enable_fetch:
            return {"doc_id": doc_id, "text": "", "error": "fetch disabled (seeded regression)"}
        d = self.by_id.get(doc_id)
        if not d:
            return {"doc_id": doc_id, "text": "", "error": "not found"}
        return {"doc_id": doc_id, "text": d["text"]}

    # -- finish (validate) -------------------------------------------------
    @staticmethod
    def validate_finish(args: dict) -> tuple[FinalAnswer | None, str | None]:
        try:
            return FinalAnswer(**args), None
        except Exception as e:  # pydantic ValidationError or bad shape
            return None, str(e)
