"""OpenTelemetry setup — a real, vendor-neutral trace of every run.

Two exporters: a console exporter (so you *see* the trace tree in the demo) and
an in-memory exporter the eval harness reads to roll spans into a cost/latency/
token scorecard. Swap in an OTLP exporter to ship to any backend — that's the
whole point of standardising on OTel instead of a proprietary tracer.
"""
from __future__ import annotations

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_MEM = InMemorySpanExporter()
_CONFIGURED = False


def setup_tracing(console: bool = True):
    """Idempotent. Returns a tracer for the `agent_eval` instrumentation scope."""
    global _CONFIGURED
    if not _CONFIGURED:
        provider = TracerProvider()
        provider.add_span_processor(BatchSpanProcessor(_MEM))
        if console:
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        _CONFIGURED = True
    return trace.get_tracer("agent_eval")


def memory_exporter() -> InMemorySpanExporter:
    return _MEM


def reset_memory() -> None:
    _MEM.clear()


def flush() -> None:
    """Force-export buffered spans (BatchSpanProcessor is async)."""
    try:
        trace.get_tracer_provider().force_flush()  # type: ignore[attr-defined]
    except Exception:
        pass
