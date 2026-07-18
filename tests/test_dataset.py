"""Deterministic data gates over the eval dataset (the fast pre-eval check).

Mirrors the 'validate your seed data in CI' pattern: no duplicate ids, required
fields present, and every expected_doc_id references a real corpus document.
"""
import json

from agent_eval.config import load_settings

s = load_settings()
CASES = [json.loads(l) for l in s.dataset_path.read_text().splitlines() if l.strip()]
CORPUS_IDS = {d["id"] for d in json.loads(s.corpus_path.read_text())}


def test_no_duplicate_case_ids():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))


def test_required_fields_present():
    for c in CASES:
        assert c.get("id") and c.get("question") and c.get("category")


def test_expected_doc_ids_reference_real_docs():
    for c in CASES:
        for doc_id in c.get("expected_doc_ids", []):
            assert doc_id in CORPUS_IDS, f"{c['id']} references unknown {doc_id}"


def test_abstain_cases_have_no_expected_docs():
    for c in CASES:
        if c.get("expect_abstain"):
            assert not c.get("expected_doc_ids")


def test_has_a_mix_of_categories():
    cats = {c["category"] for c in CASES}
    assert {"single-hop", "unanswerable"} <= cats
