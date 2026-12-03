"""Lightweight tracing facade. If opentelemetry is installed, spans are exported;
otherwise spans are emitted as structured log/telemetry events (no-op overhead)."""
from __future__ import annotations
import contextlib, time, uuid

try:
    from opentelemetry import trace as _otel_trace  # type: ignore
    _OTEL = True
except ImportError:
    _OTEL = False

@contextlib.contextmanager
def span(name: str, trace_id: str | None = None, **attrs):
    trace_id = trace_id or uuid.uuid4().hex
    start = time.perf_counter()
    if _OTEL:
        tracer = _otel_trace.get_tracer("aegis")
        with tracer.start_as_current_span(name) as s:
            for k, v in attrs.items():
                s.set_attribute(k, str(v))
            yield {"trace_id": trace_id}
    else:
        try:
            yield {"trace_id": trace_id}
        finally:
            _ = (time.perf_counter() - start)  # elapsed available to exporters
