"""The agent run loop — instrumented with OpenTelemetry.

A minimal ReAct-style loop over a JSON-action protocol: the model returns a JSON
tool call, we execute it, append the observation, and repeat until `finish`.
Every run emits a span tree (agent.run -> agent.step -> {llm.call, tool.call}) so
tokens, cost, latency and tool usage are observable — not guesswork.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from opentelemetry import trace

from .costs import est_cost
from .guardrails import apply_guardrails
from .providers.base import Provider
from .tools import Tools

_tracer = trace.get_tracer("agent_eval")

SYSTEM_PROMPT = """You are a research agent. Answer the user's question using ONLY the knowledge base.
Reply with a SINGLE JSON object and nothing else, in one of these shapes:
  {"thought": "...", "tool": "search", "args": {"query": "..."}}
  {"thought": "...", "tool": "fetch",  "args": {"doc_id": "..."}}
  {"thought": "...", "tool": "finish", "args": {"answer": "...", "citations": ["doc-id", ...]}}
Rules: search first; fetch a document before citing it; ground every claim in fetched text and cite it.
If the knowledge base does not contain the answer, finish with an honest 'I don't know' and empty citations."""

_JSON = re.compile(r"\{.*\}", re.DOTALL)


@dataclass
class AgentResult:
    question: str
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    tool_sequence: list[str] = field(default_factory=list)
    finished: bool = False
    schema_ok: bool = True
    guardrail_fired: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    steps: int = 0
    fetched_docs: dict[str, str] = field(default_factory=dict)
    error: str | None = None


def parse_action(text: str) -> dict | None:
    m = _JSON.search(text or "")
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def run_agent(question: str, provider: Provider, tools: Tools, max_steps: int = 6) -> AgentResult:
    res = AgentResult(question=question)
    messages: list[dict] = [{"role": "user", "content": question}]
    t_run = time.perf_counter()

    with _tracer.start_as_current_span("agent.run") as run_span:
        run_span.set_attribute("agent.question", question)
        run_span.set_attribute("agent.provider", provider.name)
        run_span.set_attribute("agent.model", getattr(provider, "model", ""))

        for step in range(max_steps):
            res.steps = step + 1
            with _tracer.start_as_current_span("agent.step") as step_span:
                step_span.set_attribute("step.index", step)

                # --- LLM call ---
                t0 = time.perf_counter()
                with _tracer.start_as_current_span("llm.call") as llm_span:
                    resp = provider.complete(SYSTEM_PROMPT, messages)
                    lat = round((time.perf_counter() - t0) * 1000, 1)
                    cost = est_cost(resp.model, resp.input_tokens, resp.output_tokens)
                    res.input_tokens += resp.input_tokens
                    res.output_tokens += resp.output_tokens
                    res.cost_usd = round(res.cost_usd + cost, 6)
                    llm_span.set_attribute("llm.model", resp.model)
                    llm_span.set_attribute("llm.input_tokens", resp.input_tokens)
                    llm_span.set_attribute("llm.output_tokens", resp.output_tokens)
                    llm_span.set_attribute("llm.cost_usd", cost)
                    llm_span.set_attribute("llm.latency_ms", lat)

                messages.append({"role": "assistant", "content": resp.text})
                action = parse_action(resp.text)
                if action is None or "tool" not in action:
                    res.schema_ok = False
                    res.error = "malformed action (not valid JSON with a tool)"
                    step_span.set_attribute("action.malformed", True)
                    break

                tool = action.get("tool")
                args = action.get("args", {}) or {}
                step_span.set_attribute("action.tool", str(tool))

                # --- finish ---
                if tool == "finish":
                    res.tool_sequence.append("finish")
                    model, err = tools.validate_finish(args)
                    if model is None:
                        res.schema_ok = False
                        res.error = f"finish schema invalid: {err}"
                        res.answer = str(args.get("answer", ""))
                        res.citations = list(args.get("citations", []) or [])
                    else:
                        res.answer, res.citations = model.answer, model.citations
                    cleaned, fired = apply_guardrails(res.answer)
                    res.answer, res.guardrail_fired = cleaned, fired
                    res.finished = True
                    break

                # --- search / fetch ---
                with _tracer.start_as_current_span("tool.call") as tool_span:
                    tool_span.set_attribute("tool.name", str(tool))
                    tt0 = time.perf_counter()
                    if tool == "search":
                        result = tools.search(str(args.get("query", "")))
                        ok = True
                    elif tool == "fetch":
                        result = tools.fetch(str(args.get("doc_id", "")))
                        ok = "error" not in result
                        if result.get("text"):
                            res.fetched_docs[result["doc_id"]] = result["text"]
                    else:
                        result = {"error": f"unknown tool {tool!r}"}
                        ok = False
                    tool_span.set_attribute("tool.ok", ok)
                    tool_span.set_attribute("tool.latency_ms", round((time.perf_counter() - tt0) * 1000, 1))

                res.tool_sequence.append(str(tool))
                messages.append({"role": "tool", "content": json.dumps({"tool": tool, "result": result})})

        res.latency_ms = round((time.perf_counter() - t_run) * 1000, 1)
        run_span.set_attribute("agent.finished", res.finished)
        run_span.set_attribute("agent.steps", res.steps)
    return res
