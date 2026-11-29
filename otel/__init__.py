"""JIT agent-state tracking via OpenTelemetry.

Framework span -> CanonicalEvent mappings live in otel/mappings/. The
collector (otel/collector.py) is a real OTel SDK SpanProcessor.
"""
from .canonical import (ATTR_RUN_ID, CanonicalEvent, EventKind, Framework,
                        Operation, Status, content_ref, detect_convention)
from .collector import JITSpanProcessor, install, normalize_span

__all__ = [
    "CanonicalEvent", "EventKind", "Framework", "Operation", "Status",
    "content_ref", "detect_convention", "ATTR_RUN_ID",
    "JITSpanProcessor", "install", "normalize_span",
]
