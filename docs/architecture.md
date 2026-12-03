# AEGIS Architecture

AEGIS (Adaptive Execution & GPU Inference System) answers one question: **how do we
serve ML inference workloads efficiently under constrained compute, memory, latency,
and reliability requirements?**

## Request path

```
Client -> Gateway (auth, rate limit, validation)
       -> Router (model scoring: quality - latency - cost - load)
       -> Response cache (exact-key) / Prefix cache (shared prefixes)
       -> Scheduler (FIFO | priority | SLO-aware, aging, admission control)
       -> Batch controller (size / token / wait budgets)
       -> GPU worker (per-model groups) -> KV manager (block pool, LRU)
       -> Observability (Prometheus metrics, JSON logs, lifecycle telemetry)
```

## Why these communication choices

- **In-process module calls (default build)**: one binary, deterministic tests,
  zero serialization overhead. Honest prototype choice for a single machine.
- **Redis (optional)**: response-cache backend shared across gateway replicas.
  Redis Streams would be the step up for cross-process job queues — not used in
  the default build because a single-process asyncio pipeline is faster to
  reason about and test.
- **gRPC (documented, not default)**: the Router→Worker contract is unary,
  latency-sensitive RPC — gRPC with deadlines fits when workers become separate
  processes. NATS/Kafka would fit *events* (telemetry fan-out), not the
  synchronous inference hot path.
- **PostgreSQL/SQLite**: durable metadata (request_meta, benchmark_runs). Raw
  prompts are never stored — only SHA-256 prefixes and token counts.

## Failure model

Worker heartbeat timeout -> deregistration -> queued/in-flight requests requeued
(bounded retries, then structured 503). GPU OOM in the KV pool -> LRU eviction,
then structured `gpu_out_of_memory`. Queue overflow -> HTTP 429 load shed.
Redis failure -> logged degrade to in-memory LRU. Malformed request -> 422.
Invalid model -> 400. No error is swallowed; all map to typed codes.

## Hardware modes

`AEGIS_EXECUTION_MODE=gpu|cpu|simulation`. Simulation mode drives scheduling,
batching and backpressure with real asyncio sleeps scaled from a calibrated cost
model — every metric produced in this mode is labeled as modelled, not measured.
