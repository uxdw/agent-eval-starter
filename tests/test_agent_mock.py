from agent_eval.agent import run_agent
from agent_eval.config import load_settings
from agent_eval.providers import get_provider
from agent_eval.tools import Tools


def _run(question, enable_fetch=True):
    s = load_settings()
    tools = Tools(s.corpus_path, top_k=s.search_top_k, enable_fetch=enable_fetch)
    return run_agent(question, get_provider("mock", "mock-1"), tools, max_steps=s.max_steps)


def test_answerable_is_grounded_and_cited():
    r = _run("Who created the Python programming language?")
    assert r.finished and r.schema_ok
    assert "Guido van Rossum" in r.answer
    assert r.citations == ["doc-1"]
    assert r.tool_sequence == ["search", "fetch", "finish"]


def test_unanswerable_abstains():
    r = _run("What is the capital of France?")
    assert r.finished and not r.citations
    assert "don't" in r.answer.lower()
    assert "fetch" not in r.tool_sequence  # abstained after search


def test_disabled_grounding_produces_ungrounded_citation():
    r = _run("Who created the Python programming language?", enable_fetch=False)
    # it still cites, but the doc was never actually fetched
    assert r.citations and not all(c in r.fetched_docs for c in r.citations)
