# AEGIS — Adaptive Execution & GPU Inference System

A distributed AI inference orchestration platform: intelligent model routing,
SLO-aware scheduling, dynamic batching, multi-layer caching, fault-tolerant
worker management, and GPU resource optimization.

```
CLIENTS ──► API GATEWAY (auth, rate limit, validation)
        ──► ROUTER (quality/latency/cost/load scoring, SLO feasibility)
        ──► CACHES (response / prefix / KV)
        ──► SCHEDULER (FIFO | priority | SLO-aware, aging, admission control)
        ──► BATCH CONTROLLER (size / token / wait budgets)
        ──► GPU WORKERS (INT4 / INT8 / FP16 pools, heartbeats, health)
        ──► KV MANAGER (block pool, LRU eviction, OOM handling)

OBSERVABILITY: Prometheus metrics · Grafana dashboard · JSON logs · per-request lifecycle telemetry
```

---

## Why Aegis?

LLM inference is fundamentally different from traditional web serving:

| Challenge | How Aegis addresses it |
|-----------|----------------------|
| GPU memory (KV cache) scales with sequences × length | Block-pool KV manager with LRU eviction |
| Decode is memory-bandwidth-bound, not compute-bound | Dynamic batching trades tail latency for throughput |
| Latency depends on output length, not just input | SLO-aware scheduler with deadline urgency |
| GPU resources are expensive and scarce | Multi-model routing optimizes quality/cost/latency |
| Workers fail under VRAM pressure or hardware faults | Heartbeat detection, requeue, reroute, structured recovery |
| Generic load balancers can't schedule inference | Request-aware scheduling with aging-based starvation prevention |

> **Aegis focuses on the orchestration layer.** In production, the inference
> engine (vLLM, TensorRT-LLM) handles GPU-kernel-level optimization while
> Aegis handles routing, scheduling, admission, health, and observability.

---

## Core Capabilities

### Request Lifecycle

Every request passes through 12 traced stages:

```
RECEIVED → VALIDATED → CLASSIFIED → CACHE_CHECK
→ MODEL_SELECTED → QUEUED → BATCHED
→ WORKER_SELECTED → PREFILL → DECODE → POSTPROCESS → COMPLETED
```

Each transition emits a telemetry event. Inspect any request:
`GET /api/requests/{id}/lifecycle`

### Scheduling

Three policies with configurable aging and SLO urgency:

```
effective = base_priority + aging_factor × wait_s + slo_urgency_weight × urgency
urgency = min(1, wait_ms / latency_slo_ms)
```

- **FIFO**: Fair per-arrival, but blind to SLOs
- **Priority**: Caller-specified urgency, but starves without aging
- **SLO-aware** (default): Deadline-driven with starvation freedom

Aging guarantees: any request eventually outranks any finite priority advantage.
Tested in `test_scheduler.py::test_aging_prevents_starvation`.

### Dynamic Batching

Batch controller closes on: `max_batch_size`, `max_tokens`, or `max_wait_ms`.
Aggregate throughput grows sub-linearly with batch size while per-request TPOT
degrades — the fundamental throughput vs tail-latency trade-off.

### Caching (Three Layers)

| Layer | Saves | Scope |
|-------|-------|-------|
| Response cache | Full inference call | Exact request hash (Redis or memory) |
| Prefix cache | Prefill computation | Shared system/context prefixes |
| KV cache pool | Token recomputation | Per-sequence block allocation |

### Fault Tolerance

| Failure | Detection | Response |
|---------|-----------|----------|
| Worker death | Heartbeat timeout | Deregister, requeue, reroute |
| GPU OOM | KV allocation failure | LRU eviction → structured 503 |
| Queue overload | Depth ≥ max_depth | HTTP 429 load shed |
| Redis failure | Operation exception | Degrade to memory LRU (logged) |
| Request timeout | Per-request deadline | HTTP 504 with retry hint |

### Observability

- **Prometheus** metrics: requests, latencies (P50/P95/P99), queue depth, batch size, GPU utilization, VRAM, cache hit rates, SLO violations
- **Grafana** dashboard with 5 operational panels
- **JSON structured logs** with request/trace IDs
- **OpenTelemetry** tracing facade
- **Per-request lifecycle** telemetry (12 stages)

---

## Status

| Layer | Status |
|-------|--------|
| Gateway, routing, scheduler, batcher, caches, worker manager, health, metrics | **Implemented & tested (54 tests)** |
| Benchmark framework (10 experiments + load test + GPU benchmark) | **Functional** |
| Inference execution in `simulation` mode | **Calibrated cost model** — real asyncio queueing/batching |
| GPU/CPU real-model mode | **Experimental** — engine interface + GPU benchmark harness |
| KV cache | **Simplified** block pool (no cross-sequence sharing) |
| gRPC/NATS/Kafka service split | **Designed** — documented in docs/system-design.md §18 |

Nothing here pretends to be production-ready, and no GPU/benchmark number is fabricated.

---

## Benchmark Results

All numbers in `benchmarks/results/` are produced by actually running the system,
never hand-written. Results are separated:

```
benchmarks/results/
├── simulation/    # Cost-model-driven: measures serving system (scheduling, batching, caching)
├── hardware/      # Real GPU measurements (when available)
├── plots/         # PNG graphs
└── reports/       # Summary reports
```

### Experiments

| # | Experiment | What it measures |
|---|-----------|------------------|
| E1 | Static vs Dynamic Batching | Throughput, P95, batch formation |
| E2 | FP16 vs INT8 vs INT4 | VRAM, tokens/s, latency trade-off |
| E3 | FIFO vs Priority vs SLO | Latency, SLO violations, starvation |
| E4 | Cache Effectiveness | Hit rate, latency reduction, inference savings |
| E5 | Worker Scaling | 1 vs 3 workers throughput |
| E6 | Worker Failure & Recovery | Detection time, rerouting, recovery timeline |
| E7 | Backpressure | Admission control, queue behavior, recovery |
| E8 | KV Cache Stress | Eviction, fragmentation, OOM behavior |
| LT | Load Test | Multi-level RPS, saturation detection |
| GPU | GPU Benchmark | Real model inference (when hardware available) |

---

## Quick Start

```bash
pip install -r requirements.txt
export AEGIS_API_KEY=dev-aegis-key
python -m gateway.main        # http://localhost:8000 (dashboard at /, OpenAPI at /docs)

curl -X POST localhost:8000/v1/chat/completions -H "X-API-Key: dev-aegis-key" \
  -H 'Content-Type: application/json' -d '{
    "model": "aegis-auto",
    "messages": [{"role": "user", "content": "Explain TCP congestion control"}],
    "max_tokens": 64, "latency_slo_ms": 2000
  }'
```

```bash
pytest tests/ -q              # 54 tests
python -m benchmarks.run_all  # 10 experiments + load test → results + plots
docker compose up --build     # gateway + redis + postgres + prometheus + grafana
kubectl apply -f k8s/aegis.yaml
```

---

## API

`POST /v1/chat/completions` · `GET /v1/models` · `GET /health` · `GET /ready` ·
`GET /workers` · `GET /metrics` ·
`GET /api/overview|workers|scheduler|models|caches|routing/decisions` ·
`GET /api/requests/{id}/lifecycle` · `GET /api/benchmarks` ·
`POST /admin/workers/{id}/kill|recover` (failure-injection demo).

Interactive OpenAPI docs at `/docs`.

---

## Repository Structure

```
aegis/
├── aegis/                  # Core runtime modules
│   ├── cache/              # Response, prefix, KV cache
│   ├── observability/      # Metrics, logging, tracing
│   ├── workers/            # Worker manager, health
│   ├── config.py           # YAML + env config loading
│   ├── errors.py           # Structured error taxonomy
│   ├── telemetry.py        # Request lifecycle events
│   └── db.py               # SQLite/PostgreSQL metadata
├── gateway/                # FastAPI application
│   ├── app.py              # Main runtime + API endpoints
│   ├── schemas.py          # Pydantic request models
│   └── middleware/         # Rate limiter
├── router/                 # Model routing policy
├── scheduler/              # FIFO/priority/SLO scheduler
├── batching/               # Dynamic batch controller
├── inference/              # Engine, model registry, quantization
├── benchmarks/             # Experiment framework
│   ├── run_all.py          # All experiments
│   ├── load_generator.py   # Async concurrent load generator
│   ├── metadata.py         # Run IDs, git info, GPU detection
│   └── gpu_benchmark.py    # Real GPU inference benchmark
├── tests/                  # 54 unit + integration tests
├── configs/                # YAML configuration
├── docs/                   # Design documents
├── frontend/               # Dashboard UI
├── grafana/                # Grafana dashboard
├── docker/                 # Dockerfile
├── k8s/                    # Kubernetes manifests
└── prometheus/             # Prometheus config
```

---

## Design Documents

- [System Design](docs/system-design.md) — 19 sections including 100-GPU architecture
- [Architecture](docs/architecture.md) — Components, communication, failure model
- [Scheduling](docs/scheduling.md) — Policy selection, aging, starvation freedom
- [Batching](docs/batching.md) — Throughput vs tail-latency trade-off
- [Caching](docs/caching.md) — Response / prefix / KV layers, vs PagedAttention
- [Failure Model](docs/failure-model.md) — Every failure mode and its response
- [Benchmarks](docs/benchmarks.md) — Methodology and honesty policy
- [Interview Guide](docs/interview-guide.md) — 40 Q&As with implementation references
- [Production Gap Analysis](docs/production-gap-analysis.md) — Honest feature classification
- [Demo Script](docs/demo-script.md) — 5-7 minute walkthrough

---

## Limitations

- Inference in simulation mode uses a calibrated cost model, not real GPU compute
- KV cache is a simplified block pool (no cross-sequence sharing / PagedAttention)
- Workers are in-process; production would use gRPC/similar
- No continuous iteration-level batching (vLLM-style)
- No streaming response support
- Single-process scheduler (no distributed consensus)

---

## Production Roadmap

See [docs/production-gap-analysis.md](docs/production-gap-analysis.md) for the full analysis.

**High priority**: Replace inference engine with vLLM, worker protocol → gRPC,
persistent queue, autoscaling.

**Medium priority**: Streaming responses, semantic cache, speculative decoding,
rolling deployments.

**Design ready**: 100-GPU architecture (docs/system-design.md §18), multi-region
deployment, model versioning.
