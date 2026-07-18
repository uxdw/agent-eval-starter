from agent_eval.config import load_settings
from agent_eval.tools import Tools


def _tools(enable_fetch=True):
    s = load_settings()
    return Tools(s.corpus_path, top_k=3, enable_fetch=enable_fetch)


def test_search_ranks_relevant_doc_first():
    hits = _tools().search("who created python")
    assert hits and hits[0]["doc_id"] == "doc-1"
    assert hits[0]["score"] > 0


def test_search_returns_nothing_for_irrelevant_query():
    assert _tools().search("capital of France") == []


def test_fetch_returns_text_and_handles_missing():
    t = _tools()
    assert "Guido" in t.fetch("doc-1")["text"]
    assert t.fetch("doc-999")["error"] == "not found"


def test_fetch_disabled_returns_empty():
    assert _tools(enable_fetch=False).fetch("doc-1")["text"] == ""


def test_finish_schema_validation():
    t = _tools()
    ok, err = t.validate_finish({"answer": "hello", "citations": ["doc-1"]})
    assert ok and err is None
    bad, err2 = t.validate_finish({"citations": ["doc-1"]})  # missing answer
    assert bad is None and err2
