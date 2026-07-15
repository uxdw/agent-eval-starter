"""CLI: `agent-eval run|eval|trace`."""
from __future__ import annotations

import argparse
import sys

from .agent import run_agent
from .config import load_settings
from .providers import get_provider
from .tools import Tools
from .tracing import flush, setup_tracing


def _build(settings):
    provider = get_provider(settings.provider, settings.model)
    tools = Tools(settings.corpus_path, top_k=settings.search_top_k,
                  enable_fetch=not settings.disable_fetch)
    return provider, tools


def cmd_run(args) -> int:
    settings = load_settings()
    setup_tracing(console=settings.console_trace and not args.quiet)
    provider, tools = _build(settings)
    res = run_agent(args.q, provider, tools, max_steps=settings.max_steps)
    flush()
    print("\n" + "=" * 60)
    print(f"Q: {res.question}")
    print(f"A: {res.answer}")
    print(f"citations: {res.citations}")
    print(f"tools: {' -> '.join(res.tool_sequence) or '(none)'} | steps={res.steps} | "
          f"finished={res.finished} | schema_ok={res.schema_ok} | guardrail={len(res.guardrail_fired)}")
    print(f"tokens in/out: {res.input_tokens}/{res.output_tokens} | "
          f"cost=${res.cost_usd:.6f} | latency={res.latency_ms}ms")
    return 0


def cmd_eval(args) -> int:
    from .harness.runner import run_eval  # lazy: keeps `run` importable during build
    return run_eval()


def cmd_trace(args) -> int:
    from .harness.trace import trace_scorecard
    return trace_scorecard()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agent-eval", description="agent reliability: trace + eval + guardrails")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="run the example agent on a question")
    pr.add_argument("-q", required=True, help="the question to ask")
    pr.add_argument("--quiet", action="store_true", help="suppress the console span trace")
    pr.set_defaults(func=cmd_run)

    pe = sub.add_parser("eval", help="run the eval suite -> scorecard (non-zero exit on regression)")
    pe.set_defaults(func=cmd_eval)

    pt = sub.add_parser("trace", help="roll the last run's spans into a cost/latency scorecard")
    pt.set_defaults(func=cmd_trace)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
