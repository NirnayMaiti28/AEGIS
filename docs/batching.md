# Dynamic batching

The batch controller closes a batch when ANY budget trips: max_batch_size,
max_tokens, or max_wait_ms. A request that would overflow the token budget is
requeued, not dropped.

Cost model (documented in inference/model_registry.py): aggregate decode
throughput grows sub-linearly with batch size — agg = s * (1 + beta*(B-1)^alpha),
beta=0.55, alpha=0.85 — while per-request TPOT degrades with B. That is the
fundamental trade-off: **batching buys throughput by spending tail latency**.
Experiment 1 measures both sides of that curve.
