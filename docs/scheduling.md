# Scheduling

Policies: **fifo**, **priority**, **slo** (default).

SLO-aware effective priority:

    effective = base_priority + aging_factor * wait_seconds
              + slo_urgency_weight * min(1, wait_ms / latency_slo_ms)

- **Aging** guarantees starvation freedom: any request eventually outranks any
  finite base-priority advantage. Verified by test (flood of priority-9 arrivals
  cannot starve an aged priority-0 request).
- **SLO urgency** makes deadline pressure continuous rather than a binary
  earliest-deadline-first switch, avoiding thrash when many requests share a
  deadline.
- Dequeue re-ranks the head of the heap with *current* wait times (exact for
  heaps <= 64 entries, bounded window above) because aging/urgency are dynamic
  quantities a static heap key cannot represent.

Trade-off: FIFO is fairest per-arrival but violates SLOs under burst; priority
starves the tail without aging; SLO-aware costs O(window) re-ranking per dequeue.
