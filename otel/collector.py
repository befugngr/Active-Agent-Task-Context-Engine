"""OTel span collector: framework spans -> canonical events -> sink.

Wires into the OpenTelemetry SDK as a real SpanProcessor. On span end, the
processor detects the instrumentation convention (OpenInference for
LangGraph/LlamaIndex, OpenLLMetry for CrewAI, or our canonical agent.*
namespace for custom agents), maps the span to a CanonicalEvent, assigns the
per-run arrival sequence, and hands (event, payloads) to the sink — typically
the storage layer, which persists payloads to the blob tier and events with
refs only.
"""
from __future__ import annotations

import threading
from typing import Any, Callable

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanProcessor

from .canonical import detect_convention
from .mappings.autogen import map_genai_span
from .mappings.crewai import map_crewai_span
from .mappings.custom import map_canonical_attrs
from .mappings.langgraph import map_langgraph_span
from .mappings.llamaindex import map_llamaindex_span

Sink = Callable[[Any, dict], None]


def normalize_span(*, span_name: str, attrs: dict[str, Any], trace_id: str,
                   span_id: str, parent_span_id: str = ""):
    """Detect convention and map to (CanonicalEvent, payloads) or None."""
    convention = detect_convention(attrs)
    if convention == "openllmetry":
        return map_crewai_span(span_name=span_name, attrs=attrs,
                               trace_id=trace_id, span_id=span_id,
                               parent_span_id=parent_span_id)
    if convention == "canonical":
        return map_canonical_attrs(span_name=span_name, attrs=attrs,
                                   trace_id=trace_id, span_id=span_id,
                                   parent_span_id=parent_span_id)
    if convention == "genai":
        # native OTel GenAI semconv spans (AutoGen 0.4+ et al.)
        return map_genai_span(span_name=span_name, attrs=attrs,
                              trace_id=trace_id, span_id=span_id,
                              parent_span_id=parent_span_id)
    if convention == "openinference":
        # LangGraph and LlamaIndex both instrument via OpenInference;
        # LangGraph is distinguishable by its langgraph metadata keys.
        if any(k.startswith("metadata.langgraph_") for k in attrs):
            return map_langgraph_span(span_name=span_name, attrs=attrs,
                                      trace_id=trace_id, span_id=span_id,
                                      parent_span_id=parent_span_id)
        return map_llamaindex_span(span_name=span_name, attrs=attrs,
                                   trace_id=trace_id, span_id=span_id,
                                   parent_span_id=parent_span_id)
    return None


class JITSpanProcessor(SpanProcessor):
    """Real OTel SDK span processor: on_end -> normalize -> sink."""

    def __init__(self, sink: Sink):
        self.sink = sink
        self._run_seq: dict[str, int] = {}
        self._seq_lock = threading.Lock()
        self.seen = 0
        self.mapped = 0
        self.skipped = 0

    def _next_seq(self, run_id: str) -> int:
        with self._seq_lock:
            n = self._run_seq.get(run_id, 0) + 1
            self._run_seq[run_id] = n
            return n

    def on_start(self, span, parent_context=None) -> None:  # pragma: no cover
        return None

    def on_end(self, span: ReadableSpan) -> None:
        self.seen += 1
        ctx = span.get_span_context()
        trace_id = format(ctx.trace_id, "032x") if ctx else ""
        span_id = format(ctx.span_id, "016x") if ctx else ""
        parent_id = ""
        if span.parent is not None:
            try:
                parent_id = format(span.parent.span_id, "016x")
            except AttributeError:
                parent_id = ""
        attrs = {k: v for k, v in (span.attributes or {}).items()
                 if isinstance(v, (str, int, float, bool))}
        mapped = normalize_span(span_name=span.name, attrs=attrs,
                                trace_id=trace_id, span_id=span_id,
                                parent_span_id=parent_id)
        if mapped is None:
            self.skipped += 1
            return
        ev, payloads = mapped
        if ev.seq is None:
            ev.seq = self._next_seq(ev.run_id)
        self.mapped += 1
        self.sink(ev, payloads)

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def install(sink: Sink, tracer_provider=None) -> JITSpanProcessor:
    """Attach a JITSpanProcessor to a tracer provider (default: global)."""
    provider = tracer_provider
    if provider is None:
        provider = otel_trace.get_tracer_provider()
    proc = JITSpanProcessor(sink)
    provider.add_span_processor(proc)  # type: ignore[attr-defined]
    return proc
