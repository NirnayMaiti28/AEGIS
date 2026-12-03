# AEGIS Interview Guide

Detailed technical answers referencing the actual Aegis implementation.
Use this to prepare for systems design and ML infrastructure interviews.

---

## Architecture

### 1. Why is Aegis needed?

Large-language-model inference is fundamentally different from traditional web
serving. Every request consumes GPU memory (KV cache), compute is memory-
bandwidth-bound during decode, latency depends on output length (not just input),
and GPU resources are expensive and scarce. A generic load balancer cannot:

- Route requests to models that fit the latency SLO
- Form batches that trade throughput for tail latency
- Manage per-sequence GPU memory (KV cache blocks)
- Detect that a worker's VRAM is exhausted vs. merely slow
- Apply SLO-aware scheduling with starvation prevention

Aegis addresses the **orchestration layer**: the control plane between API
consumers and the GPU execution plane.

### 2. What problem does it solve?

Serve LLM inference under constrained GPU compute, VRAM, latency SLOs, and
imperfect reliability — maximize throughput per dollar without violating
tail-latency SLOs. The system provides intelligent model routing, SLO-aware
scheduling, dynamic batching, multi-layer caching, worker health management,
backpressure, and observability.

### 3. Walk through a request

```
RECEIVED → VALIDATED (pydantic) → CLASSIFIED (token estimation)
→ CACHE_CHECK (exact response hash)
  ├─ HIT → return cached response (0 inference cost)
  └─ MISS → MODEL_SELECTED (router scores quality/latency/cost/load)
     → QUEUED (scheduler: SLO-aware priority + aging)
     → BATCHED (batch controller: size/token/wait budgets)
     → WORKER_SELECTED (least-loaded healthy worker)
     → PREFILL (compute attention for all input tokens)
     → DECODE (auto-regressive token generation)
     → POSTPROCESS → COMPLETED
```

Every transition emits a telemetry event keyed by `request_id` and `trace_id`.
Inspect via `GET /api/requests/{id}/lifecycle`.

Implementation: `gateway/app.py::AegisRuntime.handle_completion()` (lines 225-326).

### 4. Why separate router and scheduler?

**Router** answers: *which model should serve this request?*
- Considers quality, estimated latency, cost, current load
- SLO-feasibility filtering (excludes models that can't meet the deadline)
- Implementation: `router/policy.py::ModelRouter`

**Scheduler** answers: *in what order should queued requests be dispatched?*
- FIFO / priority / SLO-aware policies
- Aging for starvation prevention
- Admission control (queue depth → HTTP 429)
- Implementation: `scheduler/scheduler.py::RequestScheduler`

Separating them means routing decisions don't block scheduling, and scheduling
policies can be changed independently of the model selection logic.

### 5. What is the critical path?

```
Rate limiter → Router scoring → Scheduler enqueue/dequeue →
Batch formation → KV allocation → GPU inference (prefill + decode) →
Response construction
```

The GPU inference phase (prefill + decode) dominates. Under simulation mode,
this is modeled; under GPU mode, it's actual model execution. The scheduler
and batcher add O(μs) overhead — negligible relative to O(ms) inference.

---

## Scheduling

### 6. Why FIFO?

FIFO is the fairest policy per arrival order. Every request is served in the
order it arrives. No request starves. Simple to reason about.

**Limitation**: Under burst load, all requests wait equally regardless of
deadline — SLO violations increase because urgent requests aren't prioritized.

Implementation: `scheduler/scheduler.py` with `policy="fifo"` → effective
priority is always 0.

### 7. Why priority scheduling?

Priority scheduling lets callers express urgency (`priority=0..10`). Higher
priority requests are dequeued first.

**Limitation**: Without aging, low-priority requests starve indefinitely when
high-priority traffic is continuous. This is tested in
`test_scheduler.py::test_aging_prevents_starvation`.

### 8. Why SLO-aware scheduling?

SLO-aware scheduling combines base priority, aging, and deadline urgency:

```
effective = base_priority + aging_factor × wait_seconds
          + slo_urgency_weight × min(1, wait_ms / latency_slo_ms)
```

This means:
- A request approaching its SLO deadline gets promoted
- Urgency is continuous, not binary (avoids thrash when many share a deadline)
- Aging still guarantees starvation freedom

Implementation: `scheduler/scheduler.py::_effective_priority()`.

### 9. How does aging prevent starvation?

Aging adds `aging_factor × wait_seconds` to every request's effective priority.
Since wait time grows without bound, any request's effective priority eventually
exceeds any finite base-priority advantage. This is mathematically guaranteed
regardless of arrival rate.

**Tested**: `test_scheduler.py::test_aging_prevents_starvation` — enqueue a
priority-0 request, wait, flood 20 priority-9 requests → the old request
is still dequeued first because `1000.0 × 0.05s = 50` outranks `9`.

### 10. What happens under overload?

1. Queue depth reaches `max_depth` → admission control rejects with HTTP 429
   (`QueueOverloadError`)
2. Rate limiter fires → HTTP 429 (`RateLimitedError`) for RPS/TPS/concurrency
3. Per-request timeout → HTTP 504 (`RequestTimeoutError`)
4. All of these are structured errors with `retryable: true`

The system never silently drops requests. See `docs/failure-model.md`.

---

## Inference

### 11. What is prefill?

Prefill processes all input tokens in parallel to compute the initial KV cache
entries. It's compute-bound (matrix multiplications over the full prompt).
Latency scales with prompt length.

In Aegis: `profile.prefill_ms(tokens)` in the cost model; actual GPU prefill
in real mode.

### 12. What is decode?

Decode generates output tokens one at a time (auto-regressive). Each step
reads the entire KV cache to compute attention, making it memory-bandwidth-
bound. Latency scales with output length.

In Aegis: `profile.tpot_ms(batch_size)` models per-token decode time.

### 13. What is TTFT?

**Time To First Token** — from request arrival to the first output token.
Dominated by queue wait + prefill time. Users perceive TTFT as "responsiveness."

In Aegis: measured as `prefill_ms + tpot_ms` per request; reported in
`aegis.ttft_ms` of every response.

### 14. What is TPOT?

**Time Per Output Token** — average time between successive output tokens
during decode. Determines streaming speed. Degrades with batch size because
memory bandwidth is shared.

In Aegis: `profile.tpot_ms(batch_size)` uses the sub-linear throughput model:
`agg = s × (1 + 0.55 × (B-1)^0.85)`, so per-request TPOT = `1000 / (agg/B)`.

### 15. Why does batching improve throughput?

Batching amortizes the fixed overhead of GPU kernel launches and memory
transfers across multiple sequences. Aggregate decode throughput grows
sub-linearly with batch size. With 8 sequences, aggregate throughput might
be 4× single-sequence throughput — serving 4× more requests per second.

### 16. Why can batching hurt latency?

Per-request decode speed degrades because memory bandwidth is shared across
all sequences in the batch. TPOT at batch=8 is worse than TPOT at batch=1.
The individual request waits longer per token, even though the GPU serves
more total tokens/second. This is the fundamental **throughput vs tail-latency
trade-off**.

Implementation: `batching/batcher.py::BatchController` closes batches at
`max_batch_size`, `max_tokens`, or `max_wait_ms` — all configurable.

### 17. What is KV cache?

During transformer inference, each layer computes Key and Value tensors for
each token. These are cached to avoid recomputation during decode. KV cache
size = `2 × n_layers × n_heads × head_dim × sequence_length × bytes_per_param`.

For a 7B model with 4K context at FP16: ~2.8GB of KV cache per sequence.

### 18. Why does KV cache consume so much memory?

KV cache scales with `sequence_length × model_size × batch_size`. With
continuous batching, multiple sequences share GPU memory simultaneously.
A 7B FP16 model serving 32 concurrent sequences at 4K context could need
~90GB just for KV cache — more than an A100's 80GB.

Implementation: `aegis/cache/kv_cache.py::KVCacheManager` — block pool with
LRU eviction and structured OOM errors.

---

## Distributed Systems

### 19. What happens when a worker dies?

1. Heartbeat timeout (`heartbeat_timeout_s`, default 15s)
2. `WorkerManager.check_health()` detects → `deregister(reason="heartbeat_timeout")`
3. Worker status → `DOWN`, removed from routing pool
4. In-flight requests → retried (up to 3×), then `WorkerUnavailableError` (503)
5. Queued requests → rerouted to remaining healthy workers
6. When worker restarts → re-registers or heartbeats back → `HEALTHY`

Tested: `test_integration.py::test_worker_failure_and_recovery`,
`test_worker_manager.py::test_register_heartbeat_deregister_recover`,
Experiment 6 (timeline).

### 20. What happens when Redis dies?

Redis is used only for the response cache backend (optional).

1. Redis operation throws exception → caught in `ResponseCache.get/put`
2. `self._redis = None`, `self.backend = "memory(degraded)"`
3. Log warning: `redis_failure_midoperation`
4. System continues with in-memory LRU cache
5. Inference remains fully available

**What degrades**: Shared cache across gateway replicas. Each replica's
cache becomes local.

**What doesn't degrade**: Inference, scheduling, routing, KV cache, metrics.

Implementation: `aegis/cache/response_cache.py` lines 55-60.

### 21. What happens when the scheduler dies?

In the current architecture, the scheduler is in-process with the gateway.
If the gateway process dies, all in-flight requests are lost.

**Production mitigation**: Persistent queue (Redis Streams, Kafka), separate
scheduler service, multiple gateway replicas behind a load balancer. See
`docs/production-gap-analysis.md`.

### 22. How do you prevent duplicate execution?

1. Request IDs are unique (`req-{counter}-{uuid}`)
2. Futures are checked `not r.future.done()` before execution
3. Cache deduplication (same payload → same cache key → served from cache)

**Production gap**: At-most-once is not guaranteed across process restarts
without a durable deduplication store. Documented in gap analysis.

### 23. How would you scale to 100 GPUs?

See `docs/system-design.md` Section 12 (expanded).

```
Global Router (multi-region)
  └─ Regional Schedulers (sharded by model family)
       └─ Worker Pools (GPU affinity groups)
            └─ Workers (gRPC, local KV cache)
```

Key changes: sharded queues, gRPC worker protocol, distributed KV cache,
autoscaling on queue-depth SLOs, health aggregation.

### 24. How would you scale to 1,000 GPUs?

Everything from 100-GPU plus:
- Multi-region routing with geo-affinity
- Model replication with version-aware routing
- Pipeline parallelism for large models (>70B)
- Tensor parallelism across GPU groups (NVLink/NVSwitch)
- Distributed consensus for scheduler state (Raft/Paxos)
- Hierarchical health checking (per-node → per-rack → per-region)

---

## ML Infrastructure

### 25. Why INT4?

INT4 quantization reduces model weights to 4 bits per parameter.
- **VRAM**: ~0.5 bytes/param (vs 2 bytes for FP16) → 4× memory savings
- **Speed**: Faster decode (less memory bandwidth needed)
- **Quality**: Small accuracy loss (typically 1-4% on benchmarks)
- **Use case**: When VRAM is the bottleneck and slight quality loss is acceptable

### 26. Why INT8?

INT8 is a middle ground:
- **VRAM**: ~1 byte/param → 2× savings vs FP16
- **Speed**: ~1.6× faster decode than FP16
- **Quality**: Minimal accuracy loss (<1% typically)
- **Use case**: Best quality/efficiency trade-off for most applications

### 27. Why FP16?

FP16 preserves full model quality:
- **VRAM**: ~2 bytes/param → baseline
- **Speed**: Baseline decode speed
- **Quality**: No quantization loss
- **Use case**: When quality is paramount and VRAM is available

### 28. What is the quantization trade-off?

```
Quality ←→ Efficiency
FP16: highest quality, most VRAM, slowest per-token
INT8: slight quality loss, half VRAM, ~1.6× faster
INT4: measurable quality loss, quarter VRAM, ~2.2× faster
```

The router in Aegis scores this trade-off: `quality × w_q - latency × w_l -
cost × w_c` and restricts to SLO-feasible models. A tight SLO may force INT4
selection even though FP16 would produce better quality.

Implementation: `inference/quantization.py`, `router/policy.py::ModelRouter.score()`.

### 29. Why not simply use vLLM?

**Aegis is not an inference engine.** It's an **orchestration layer**.

vLLM solves: PagedAttention, continuous iteration-level batching, prefix sharing,
speculative decoding — the *GPU-kernel-level* optimization.

Aegis solves: multi-model routing, SLO-aware scheduling, admission control,
worker health management, backpressure, observability — the *system-level*
orchestration.

In production, you would compose them:

```
Aegis (orchestration)
  ├─ routing, scheduling, admission, health, observability
  └─ vLLM / TensorRT-LLM / SGLang (inference engine per worker)
```

### 30. What would you replace with vLLM in production?

- `InferenceEngine.run_batch()` → vLLM's `AsyncLLMEngine`
- `KVCacheManager` → vLLM's PagedAttention block manager
- Batch formation → vLLM's continuous batching with iteration-level scheduling
- Token generation → vLLM's optimized CUDA kernels

What you'd keep from Aegis:
- Multi-model routing
- SLO-aware global scheduling
- Worker health management
- Response/prefix caching layer
- Observability and metrics
- Admission control

---

## Performance

### 31. Where is the bottleneck?

In simulation mode: the cost model's `asyncio.sleep()` dominates.
In GPU mode: decode phase (memory-bandwidth-bound auto-regressive generation).

The system is designed so the **scheduler, batcher, and router add negligible
overhead** (μs) relative to inference (ms-to-seconds). The load test
(`benchmarks/results/simulation/loadtest.json`) measures where saturation occurs.

### 32. What determines P99?

P99 latency is determined by:
1. **Queue wait** — how long the request sits in the scheduler queue
2. **Batch wait** — how long the batcher waits to form a batch
3. **Prefill** — input processing (scales with prompt length)
4. **Decode** — output generation (scales with output length × batch size)
5. **Tail effects** — KV cache eviction, worker recovery, GC pauses

Under low load, P99 ≈ inference time. Under high load, queue wait dominates.

### 33. How did you find the saturation point?

The load test runs at increasing RPS (10, 25, 50, 100) and checks:
1. P99 exceeds SLO
2. Queue depth grows continuously
3. Error rate exceeds threshold
4. Throughput plateaus while load increases

Saturation is reported with the specific indicator that triggered it, or
`null` if no saturation was observed. See `SaturationConfig` in
`benchmarks/load_generator.py`.

### 34. What happens when VRAM is exhausted?

1. `KVCacheManager.allocate()` → tries LRU eviction to free blocks
2. If still insufficient → raises `GPUOOMError` (HTTP 503, `retryable: true`)
3. The request receives a structured error: `{"error": {"code": "gpu_out_of_memory"}}`
4. The KV blocks are NOT leaked — cleanup happens in `finally` blocks

Tested: `test_kv_cache.py::test_oom_when_nothing_evictable_possible`,
Experiment 8 (KV cache stress).

### 35. How would you improve throughput?

1. **Larger batches** — trade tail latency for aggregate throughput
2. **INT4 quantization** — faster decode, more sequences in VRAM
3. **Prefix caching** — avoid redundant prefill for shared system prompts
4. **More workers** — horizontal scaling
5. **Continuous batching** — insert new sequences mid-decode (vLLM-style)
6. **Speculative decoding** — use a small draft model to generate candidates

---

## Production

### 36. What would you change before production?

See `docs/production-gap-analysis.md` for the full list. Top items:
1. Replace simulation engine with vLLM/TGI
2. Worker protocol → gRPC with deadlines
3. Queue → durable (Redis Streams/Kafka)
4. KV cache → PagedAttention
5. Autoscaling on queue-depth SLOs
6. Security hardening (mTLS, RBAC)
7. Multi-region deployment

### 37. How would you provide high availability?

- Multiple gateway replicas behind a load balancer
- Shared Redis cache for cross-replica deduplication
- Worker pools with N+1 redundancy
- Health-check-based routing (unhealthy workers removed in <15s)
- Persistent queue for in-flight request durability

### 38. How would you perform rolling upgrades?

1. Deploy new version to a canary worker pool
2. Route a small percentage of traffic to canary
3. Monitor error rate, latency, quality metrics
4. Gradually increase canary traffic
5. Drain old workers (stop accepting, finish in-flight)
6. Full rollout

Model updates follow the same pattern with version-aware routing.

### 39. How would you handle model versioning?

- `model_id` includes version: `llama-3.2-3b-v2:INT4`
- Router can score version-specific quality metrics
- Gradual rollout via routing weights
- A/B testing by assigning users to model versions
- Rollback by adjusting routing weights, not redeploying

### 40. How would you perform autoscaling?

Scale signals:
- Queue depth > threshold for sustained period
- P99 latency approaching SLO boundary
- GPU utilization > 90% sustained
- Request rate growth trend

Scale actions:
- Add workers to existing GPU pool
- Provision new GPU instances (cloud)
- Load alternative models (smaller/quantized) to reduce per-request cost

Scale-down: drain workers when utilization drops below threshold.
