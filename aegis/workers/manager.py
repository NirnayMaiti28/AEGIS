"""Worker registry + health checker. Heartbeats, timeout deregistration, recovery."""
from __future__ import annotations
import threading, time
from dataclasses import dataclass, field, asdict

@dataclass
class WorkerState:
    worker_id: str
    gpu_type: str
    vram_total_gb: float
    supports: list[str]
    model_loaded: str | None = None
    precision: str | None = None
    utilization: float = 0.0
    queue_depth: int = 0
    active_requests: int = 0
    tokens_served: int = 0
    status: str = "HEALTHY"
    last_heartbeat: float = field(default_factory=time.monotonic)

    def supports_key(self, model_key: str) -> bool:
        return model_key in self.supports

    def to_dict(self) -> dict:
        return asdict(self)

class WorkerManager:
    def __init__(self, heartbeat_timeout_s: float = 15.0, metrics=None, logger=None):
        self.workers: dict[str, WorkerState] = {}
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.metrics = metrics
        self.log = logger
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._monitor: threading.Thread | None = None
        self.deregistrations = 0

    def register(self, worker: WorkerState) -> None:
        with self._lock:
            recovered = worker.worker_id in self.workers and \
                self.workers[worker.worker_id].status != "HEALTHY"
            worker.status = "HEALTHY"
            worker.last_heartbeat = time.monotonic()
            self.workers[worker.worker_id] = worker
        if self.log:
            self.log.info("worker_recovered" if recovered else "worker_registered",
                          extra={"worker_id": worker.worker_id, "component": "worker_manager"})

    def heartbeat(self, worker_id: str, utilization: float, queue_depth: int,
                  active_requests: int, model_loaded: str | None = None,
                  precision: str | None = None) -> bool:
        with self._lock:
            w = self.workers.get(worker_id)
            if w is None:
                return False
            w.utilization = max(0.0, min(1.0, utilization))
            w.queue_depth = queue_depth
            w.active_requests = active_requests
            w.last_heartbeat = time.monotonic()
            if model_loaded:
                w.model_loaded = model_loaded
                w.precision = precision
            if w.status != "HEALTHY":
                w.status = "HEALTHY"
                if self.log:
                    self.log.info("worker_recovered",
                                  extra={"worker_id": worker_id, "component": "worker_manager"})
            return True

    def deregister(self, worker_id: str, reason: str) -> bool:
        with self._lock:
            w = self.workers.get(worker_id)
            if w is None or w.status == "DOWN":
                return False
            w.status = "DOWN"
            self.deregistrations += 1
        if self.log:
            self.log.warning("worker_deregistered", extra={"worker_id": worker_id,
                                                           "component": "worker_manager"})
        if self.metrics:
            self.metrics.inc("worker_deregistrations", reason=reason)
        return True

    def check_health(self) -> list[str]:
        """Mark workers whose heartbeat timed out. Returns timed-out ids."""
        now = time.monotonic()
        timed_out = []
        with self._lock:
            for w in self.workers.values():
                if w.status == "HEALTHY" and now - w.last_heartbeat > self.heartbeat_timeout_s:
                    timed_out.append(w.worker_id)
        for wid in timed_out:
            self.deregister(wid, reason="heartbeat_timeout")
        return timed_out

    def start_monitor(self, interval_s: float = 2.0) -> None:
        def loop():
            while not self._stop.wait(interval_s):
                self.check_health()
        self._monitor = threading.Thread(target=loop, daemon=True, name="health-monitor")
        self._monitor.start()

    def stop_monitor(self) -> None:
        self._stop.set()

    def healthy(self, model_key: str | None = None) -> list[WorkerState]:
        with self._lock:
            ws = [w for w in self.workers.values() if w.status == "HEALTHY"]
        if model_key:
            ws = [w for w in ws if w.supports_key(model_key)]
        return ws

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [w.to_dict() for w in self.workers.values()]
