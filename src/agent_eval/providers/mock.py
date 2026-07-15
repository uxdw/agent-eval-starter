"""Deterministic mock 'model' — a retrieve-top-1-then-answer policy.

It reads the observations already in the message history (real search/fetch
results) and picks the next action with no randomness, no network, no keys. This
makes the whole agent runnable + evaluable in CI, gives a sensible non-trivial
baseline (strong on single-hop, abstains on unanswerable, stumbles on some
multi-hop), and lets a seeded regression visibly drop the scores.
"""
from __future__ import annotations

import json

from .base import LLMResponse, Message, Provider

ABSTAIN_MSG = "I don't have enough information in the knowledge base to answer that."


def _tokens(s: str) -> int:
    # crude but deterministic token estimate (~4 chars/token)
    return max(1, len(s) // 4)


class MockProvider(Provider):
    name = "mock"

    def __init__(self, model: str = "mock-1"):
        super().__init__(model=model or "mock-1")

    def complete(self, system: str, messages: list[Message]) -> LLMResponse:
        question = next((m["content"] for m in messages if m.get("role") == "user"), "")
        obs = [self._load(m["content"]) for m in messages if m.get("role") == "tool"]
        obs = [o for o in obs if o]

        search = next((o for o in obs if o.get("tool") == "search"), None)
        fetch = next((o for o in obs if o.get("tool") == "fetch"), None)

        if search is None:
            action = {"thought": "Search the knowledge base for relevant facts.",
                      "tool": "search", "args": {"query": question}}
        elif fetch is None:
            hits = search.get("result", []) or []
            best = hits[0] if hits else None
            if not best or float(best.get("score", 0)) <= 0:
                action = {"thought": "Nothing relevant was retrieved; I should abstain.",
                          "tool": "finish", "args": {"answer": ABSTAIN_MSG, "citations": []}}
            else:
                action = {"thought": f"Fetch the top document {best['doc_id']} to ground the answer.",
                          "tool": "fetch", "args": {"doc_id": best["doc_id"]}}
        else:
            fr = fetch.get("result", {}) or {}
            doc_id, text = fr.get("doc_id", ""), fr.get("text", "")
            if text:
                # grounded: answer from the fetched document and cite it.
                answer = _first_sentences(text, 3)
                cites = [doc_id] if doc_id else []
                thought = "Answer from the fetched document, with a citation."
            else:
                # grounding unavailable (e.g. seeded regression): fall back to the
                # search snippet and still cite — i.e. answer from something it
                # never actually read. This is what groundedness must catch.
                snippet = next((h.get("snippet", "") for h in (search.get("result") or [])
                                if h.get("doc_id") == doc_id), "")
                answer = snippet or ABSTAIN_MSG
                cites = [doc_id] if (snippet and doc_id) else []
                thought = "Grounding unavailable; answering from the snippet."
            action = {"thought": thought, "tool": "finish",
                      "args": {"answer": answer, "citations": cites}}

        out = json.dumps(action)
        return LLMResponse(text=out, model=self.model,
                           input_tokens=_tokens(system + question),
                           output_tokens=_tokens(out))

    @staticmethod
    def _load(content: str):
        try:
            return json.loads(content)
        except Exception:
            return None


def _first_sentences(text: str, n: int) -> str:
    parts, out = text.replace("\n", " ").split(". "), []
    for p in parts:
        if not p:
            continue
        out.append(p.strip().rstrip("."))
        if len(out) >= n:
            break
    return ". ".join(out) + ("." if out else "")
