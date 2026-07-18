"""Central config — one dataclass, env-overridable. No magic.

Env is read fresh in load_settings() on every call (not baked in at import), so
runtime overrides like AES_DISABLE_FETCH=1 always take effect.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    provider: str
    model: str
    max_steps: int
    search_top_k: int
    abstain_threshold: float  # below this best-retrieval score the agent abstains
    corpus_path: Path
    dataset_path: Path
    baseline_path: Path
    console_trace: bool
    disable_fetch: bool  # seeded-regression switch for the demo: skip grounding


def load_settings() -> Settings:
    return Settings(
        provider=os.environ.get("AES_PROVIDER", "mock"),
        model=os.environ.get("AES_MODEL", "mock-1"),
        max_steps=int(os.environ.get("AES_MAX_STEPS", "6")),
        search_top_k=int(os.environ.get("AES_SEARCH_TOP_K", "3")),
        abstain_threshold=float(os.environ.get("AES_ABSTAIN_THRESHOLD", "0.15")),
        corpus_path=Path(os.environ.get("AES_CORPUS", str(REPO_ROOT / "data" / "corpus.json"))),
        dataset_path=Path(os.environ.get("AES_DATASET", str(REPO_ROOT / "evals" / "dataset.jsonl"))),
        baseline_path=Path(os.environ.get("AES_BASELINE", str(REPO_ROOT / "evals" / "baseline.json"))),
        console_trace=_env_bool("AES_CONSOLE_TRACE", True),
        disable_fetch=_env_bool("AES_DISABLE_FETCH", False),
    )
