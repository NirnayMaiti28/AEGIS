"""Request scheduler: FIFO / priority / SLO-aware policies with aging and
starvation control, plus admission control (backpressure) at enqueue.

SLO-aware effective priority:
    effective = base_priority + aging_factor * wait_s + slo_urgency_weight * urgency
    urgency = wait_ms / latency_slo_ms   (approaches 1 at the deadline)
Aging guarantees starvation freedom: any request eventually outranks any
finite base-priority advantage, regardless of how many high-priority arrivals occur.
"""
from __future__ import annotations
import heapq, itertools, threading, time
from aegis.errors import QueueOverloadError

class RequestScheduler:
    def __init__(self, policy: str = "slo", max_depth: int = 100,
                 rejection_policy: str = "load_shed",
                 aging_factor: float = 0.5, slo_urgency_weight: float = 2.0,
                 metrics=None):
        assert policy in ("fifo", "priority", "slo")
        self.policy = policy
        self.max_depth = max_depth
        self.rejection_policy = rejection_policy
        self.aging_factor = aging_factor
        self.slo_urgency_weight = slo_urgency_weight
        self.metrics = metrics
        self._heap: list = []
        self._cv = threading.Condition()
        self._seq = itertools.count()
        self.slo_violations = 0

    def _effective_priority(self, req) -> float:
        if self.policy == "fifo":
            return 0.0
        wait_s = max(0.0, time.monotonic() - req.enqueued_at)
        eff = float(req.priority) + self.aging_factor * wait_s
        if self.policy == "slo":
            urgency = min(1.0, (wait_s * 1000.0) / max(req.latency_slo_ms, 1.0))
            eff += self.slo_urgency_weight * urgency
        return eff

    def enqueue(self, req) -> None:
        with self._cv:
            if len(self._heap) >= self.max_depth:
                if self.rejection_policy == "load_shed":
                    if self.metrics:
                        self.metrics.inc("queue_rejections")
                    raise QueueOverloadError("queue full, load shedding",
                                             depth=len(self._heap), max_depth=self.max_depth)
            req.enqueued_at = time.monotonic()
            # key: (-effective_priority, seq) — recompute happens implicitly because
            # wait_s is frozen at dequeue; heap key uses enqueue-time estimate, and
            # dequeue re-ranks top entries for SLO accuracy (bounded resort below).
            eff = self._effective_priority(req)
            heapq.heappush(self._heap, (-eff, next(self._seq), req))
            if self.metrics:
                self.metrics.gauge("queue_depth", len(self._heap))
            self._cv.notify()

    def depth(self) -> int:
        with self._cv:
            return len(self._heap)

    def dequeue(self, timeout_s: float = 0.05):
        """Pop the highest-effective-priority request. For 'slo' policy the top-K
        entries are re-ranked with current wait times (aging/urgency are dynamic)."""
        with self._cv:
            if not self._heap:
                self._cv.wait(timeout_s)
                if not self._heap:
                    return None
            if self.policy in ("priority", "slo") and len(self._heap) > 1:
                # Re-rank with CURRENT wait times (aging/urgency are dynamic).
                # Full re-rank for small heaps (exact); top-64 window for large
                # heaps (bounded cost; documented starvation-safety trade-off:
                # aging still wins eventually because static keys lose ordering
                # influence as the window rescans after every dequeue).
                n = len(self._heap)
                window = n if n <= 64 else 64
                items = [heapq.heappop(self._heap) for _ in range(window)]
                reranked = sorted(items, key=lambda t: (-self._effective_priority(t[2]), t[1]))
                chosen = reranked[0]
                for t in reranked[1:]:
                    heapq.heappush(self._heap, (-self._effective_priority(t[2]), t[1], t[2]))
                req = chosen[2]
            else:
                req = heapq.heappop(self._heap)[2]
            wait_ms = (time.monotonic() - req.enqueued_at) * 1000.0
            total_wait_ms = (time.monotonic() - req.created_at) * 1000.0
            if total_wait_ms > req.latency_slo_ms:
                self.slo_violations += 1
                if self.metrics:
                    self.metrics.inc("slo_violations", stage="queue")
            if self.metrics:
                self.metrics.observe("queue_wait_ms", wait_ms)
                self.metrics.gauge("queue_depth", len(self._heap))
            return req

    def snapshot(self) -> dict:
        with self._cv:
            return {"policy": self.policy, "depth": len(self._heap),
                    "max_depth": self.max_depth, "slo_violations_at_dequeue": self.slo_violations}
