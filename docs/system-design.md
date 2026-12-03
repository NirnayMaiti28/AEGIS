# AEGIS System Design Document

1. **Problem statement** — serve LLM inference under constrained GPU compute,
   VRAM, latency SLOs, and imperfect reliability; maximize throughput per dollar
   without violating tail-latency SLOs.
2. **Requirements** — OpenAI-compatible API; intelligent model routing; SLO-aware
   scheduling; continuous batching; KV/prefix/response caching; worker health
   management; backpressure; observability; reproducible benchmarks.
3. **Non-functional requirements (targets, not claims)** — availability 99.9%;
   P95 < 1s and P99 < 2s under target workload; error rate < 1%; worker
   recovery < 30s; deterministic rejection when capacity is exceeded. Measured
   performance is reported separately in benchmarks/results/*.json.
4. **Architecture** — see docs/architecture.md.
5. **Request lifecycle** — RECEIVED, VALIDATED, CLASSIFIED, CACHE_CHECK,
   MODEL_SELECTED, WORKER_SELECTED, QUEUED, BATCHED, PREFILL, DECODE,
   POSTPROCESS, COMPLETED. Every transition emits a telemetry event keyed by
   request_id and trace_id (inspect via /api/requests/{id}/lifecycle).
6. **Data flow** — gateway -> router -> caches -> scheduler -> batcher -> worker
   -> kv manager; metadata -> postgres/sqlite; metrics -> prometheus.
7. **Scheduling** — docs/scheduling.md.
8. **Model routing** — score = w_q*quality - w_l*latency_norm - w_c*cost_norm
   - w_load*load_norm over all registry profiles; when any profile is
   SLO-feasible, infeasible ones are excluded. Configurable weights.
9. **Caching** — docs/caching.md.
10. **GPU resource management** — per-worker KV block pool; VRAM per model
    profile; worker selection = least-active among healthy supporters.
11. **Failure handling** — docs/failure-model.md.
12. **Scalability** — horizontal gateway replicas (shared Redis cache), worker
    pools partitioned by model, queue sharding. Path to 100 GPUs: workers become
    gRPC services behind the same WorkerManager contract; scheduler becomes a
    sharded queue with global admission control.
13. **Observability** — Prometheus metrics (requests, latency histograms, queue,
    batch, GPU util/VRAM, cache, SLO violations), Grafana dashboard
    (grafana/dashboards/aegis-overview.json), JSON logs, optional OTel spans.
14. **Security** — API-key auth, 1MB body limit, token-bucket rate limits,
    pydantic validation, per-request timeouts, env-var secrets, CORS config,
    audit log of auth failures.
15. **Trade-offs** — batching: throughput vs tail latency; quantization:
    quality vs cost/VRAM; SLO scheduling: fairness vs deadline compliance;
    in-process vs split services: simplicity vs independent scaling.
16. **Bottlenecks** — decode is memory-bandwidth-bound; batching helps until
    TPOT degradation outweighs aggregation; queue wait dominates under
    saturation; the load test's job is to find exactly where.
17. **Future improvements** — continuous batching with iteration-level
    preemption (vLLM-style), chunked prefill, speculative decoding, semantic
    (embedding) cache, disaggregated prefill/decode pools, real gRPC worker
    protocol, autoscaling on queue-depth SLOs.

---

## 18. Scale-to-100-GPUs Architecture

This is a design exercise — not implemented. It describes how Aegis's
architecture would evolve to serve inference across 100 GPUs.

### Architecture

```
                    ┌─────────────────────┐
                    │   Global Load       │
                    │   Balancer (L7)     │
                    └──────┬──────────────┘
                           │
              ┌────────────┼────────────────┐
              │            │                │
    ┌─────────▼──┐  ┌──────▼─────┐  ┌──────▼─────┐
    │ Gateway    │  │ Gateway    │  │ Gateway    │
    │ Replica 1  │  │ Replica 2  │  │ Replica N  │
    └─────┬──────┘  └──────┬─────┘  └──────┬─────┘
          │                │               │
    ┌─────▼────────────────▼───────────────▼─────┐
    │           Shared Redis Cluster              │
    │   (response cache, deduplication, config)   │
    └─────────────────────┬──────────────────────┘
                          │
    ┌─────────────────────▼──────────────────────┐
    │         Global Scheduler Service            │
    │   (sharded queues by model family)          │
    │   ┌─────┐  ┌─────┐  ┌─────┐  ┌─────┐      │
    │   │ Q₁  │  │ Q₂  │  │ Q₃  │  │ Q₄  │      │
    │   │llama│  │mistr│  │gpt  │  │other│      │
    │   └──┬──┘  └──┬──┘  └──┬──┘  └──┬──┘      │
    └──────┼────────┼────────┼────────┼──────────┘
           │        │        │        │
    ┌──────▼────────▼────────▼────────▼──────────┐
    │         Worker Pool Manager                 │
    │   (GPU affinity, model placement,           │
    │    health aggregation)                       │
    │                                              │
    │   Pool A: 4×A100 (llama-70b TP=4)           │
    │   Pool B: 16×L4 (mistral-7b replicas)       │
    │   Pool C: 8×A100 (llama-3.1-8b replicas)    │
    │   Pool D: ...                                │
    └──────────────────────────────────────────────┘
```

### Key Design Decisions

**Global routing**: The L7 load balancer distributes API requests across
gateway replicas. Gateways are stateless; all shared state lives in Redis.

**Sharded queues**: One queue per model family eliminates head-of-line
blocking between model types. SLO-aware scheduling operates within each
shard. Global admission control limits total system load.

**Worker pools**: GPUs are grouped by model affinity:
- Large models (70B+): tensor parallel across 4-8 GPUs with NVLink
- Medium models (7-13B): single GPU, multiple replicas
- Small models (3B): oversubscribed, many replicas per GPU

**GPU affinity**: Workers pin to specific GPUs. Model loading is expensive
(10-60s for large models), so workers keep models resident and the scheduler
routes to workers with the model already loaded.

**Autoscaling signals**:
- Queue depth per shard > threshold for sustained period
- P99 latency approaching SLO boundary
- GPU utilization > 90% sustained
- Scale-down when utilization < 30% sustained

**Health checking**: Two levels:
1. Per-worker heartbeat (gRPC health streaming, 5s interval)
2. Per-pool health aggregation (pool marked degraded if >30% workers down)

**Distributed metrics**: Each worker reports to a Prometheus endpoint.
Grafana aggregates across all workers. Alerting on SLO violation rate,
error rate, and queue depth growth.

### Capacity Planning

For 100 GPUs serving a mix of 7B and 70B models:

| Pool | GPUs | Model | Batch | Throughput est. | Concurrent |
|------|------|-------|-------|-----------------|-----------|
| A | 8 (2×TP4) | llama-70b FP16 | 16 | ~1200 tok/s | 32 seq |
| B | 40 | mistral-7b INT4 | 32 | ~40000 tok/s | 1280 seq |
| C | 32 | llama-8b FP16 | 16 | ~25000 tok/s | 512 seq |
| D | 20 | reserve/canary | — | — | — |

These numbers are illustrative, not measured. Real throughput depends on
hardware, model, precision, prompt distribution, and batch dynamics.

### What Changes from Current Architecture

| Current (1-process) | 100-GPU |
|---------------------|---------|
| In-process module calls | gRPC worker protocol |
| In-memory queue | Sharded persistent queue (Redis Streams) |
| Single scheduler | Per-shard scheduler + global admission |
| No autoscaling | Queue-depth-SLO autoscaler |
| In-process KV cache | Per-worker KV (vLLM PagedAttention) |
| No model placement | Placement optimizer (bin-packing) |
| Single Redis | Redis Cluster |

---

## 19. Aegis vs vLLM: Complementary Layers

Aegis is NOT intended to replace an optimized inference engine.

```
Aegis (orchestration layer)
  ├─ Multi-model routing
  ├─ SLO-aware scheduling
  ├─ Admission control + backpressure
  ├─ Worker health management
  ├─ Response/prefix caching
  ├─ Observability
  │
  └─► vLLM / TensorRT-LLM / SGLang (inference engine)
       ├─ PagedAttention
       ├─ Continuous iteration-level batching
       ├─ Optimized CUDA kernels
       ├─ Speculative decoding
       └─ Model-level KV cache management
```

In a production deployment, each Aegis worker would wrap a vLLM
`AsyncLLMEngine` instance. Aegis handles the system-level orchestration
(which model, which worker, in what order, with what backpressure);
vLLM handles the GPU-level optimization (how to execute inference
efficiently on the hardware).

Aegis does NOT claim to outperform vLLM at inference execution.

