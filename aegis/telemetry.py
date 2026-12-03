"""Request lifecycle telemetry. Every stage transition emits a structured event."""
from __future__ import annotations
import json, threading, time, uuid, itertools
from dataclasses import dataclass, field
from typing import Any, Optional

STAGES = ["RECEIVED","VALIDATED","CLASSIFIED","CACHE_CHECK","MODEL_SELECTED",
          "WORKER_SELECTED","QUEUED","BATCHED","PREFILL","DECODE",
          "POSTPROCESS","COMPLETED"]

@dataclass
class StageEvent:
    ts: float
    request_id: str
    trace_id: str
    stage: str
    data: dict

class TelemetrySink:
    """In-memory ring buffer + optional JSONL file. One event per stage transition."""
    def __init__(self, jsonl_path: str | None = None, capacity: int = 20000):
        self._events: list[StageEvent] = []
        self._lock = threading.Lock()
        self._capacity = capacity
        self._fh = open(jsonl_path, "a") if jsonl_path else None

    def emit(self, req: "InferenceRequest", stage: str, **data: Any) -> None:
        ev = StageEvent(time.time(), req.request_id, req.trace_id, stage, data)
        with self._lock:
            self._events.append(ev)
            if len(self._events) > self._capacity:
                self._events = self._events[-self._capacity:]
        if self._fh:
            self._fh.write(json.dumps({"ts": ev.ts, "request_id": ev.request_id,
                                       "trace_id": ev.trace_id, "stage": stage, **data}) + "\n")
            self._fh.flush()

    def events(self, request_id: str | None = None) -> list[dict]:
        with self._lock:
            evs = list(self._events)
        if request_id:
            evs = [e for e in evs if e.request_id == request_id]
        return [{"ts": e.ts, "request_id": e.request_id, "trace_id": e.trace_id,
                 "stage": e.stage, **e.data} for e in evs]

    def close(self):
        if self._fh:
            self._fh.close()

_req_counter = itertools.count(1)

@dataclass
class InferenceRequest:
    model: str
    messages: list[dict]
    temperature: float = 0.7
    max_tokens: int = 256
    stream: bool = False
    priority: int = 0               # 0=normal, higher = more urgent
    latency_slo_ms: float = 2000.0
    request_id: str = field(default_factory=lambda: f"req-{next(_req_counter):06d}-{uuid.uuid4().hex[:6]}")
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    enqueued_at: float = 0.0
    created_at: float = field(default_factory=time.time)
    # routing results
    selected_model: str = ""
    selected_precision: str = ""
    worker_id: str = ""
    prompt_tokens: int = 0
    retries: int = 0
    future: Any = None              # asyncio.Future, set by handler
    extra: dict = field(default_factory=dict)

    @property
    def prompt_text(self) -> str:
        return "\n".join(m.get("content", "") for m in self.messages)

def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4 + 1)
