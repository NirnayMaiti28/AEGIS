# Benchmark Methodology

## Principle

> NEVER fabricate benchmark results, hardware metrics, throughput, latency,
> GPU utilization, or saturation points.

Every result must clearly identify its category:

| Label | Meaning |
|-------|---------|
| **REAL GPU MEASUREMENT** | Actual inference on physical GPU hardware |
| **SIMULATION** | Cost-model-driven timing with real scheduling/batching/caching |
| **COST-MODEL ESTIMATE** | Derived from calibrated performance model, not measured |
| **SYNTHETIC LOAD TEST** | RPS/concurrency testing of the serving infrastructure |

If something cannot be measured: report `null`, `N/A`, or `Not measured`.

## Framework

`python -m benchmarks.run_all` runs 10 experiments plus a load test
against a live runtime via the real HTTP stack.

### Experiments

1. **Static vs Dynamic Batching** — throughput, P95, batch formation under concurrent load
2. **FP16 vs INT8 vs INT4** — VRAM, tokens/s, latency (cost model)
3. **FIFO vs Priority vs SLO** — latency, SLO violations, aging verification
4. **Cache Effectiveness** — cold/warm latency, hit rate, inference savings
5. **Worker Scaling** — 1 vs 3 workers throughput
6. **Worker Failure & Recovery** — kill/detect/reroute/recover timeline
7. **Backpressure** — admission control, queue behavior, recovery
8. **KV Cache Stress** — allocation, eviction, fragmentation, OOM
9. **Load Test** — multi-level RPS with saturation detection
10. **GPU Benchmark** — real model inference (hardware-dependent)

### Saturation Detection

Saturation is defined as the point where at least one of:
1. P99 latency exceeds configured SLO
2. Queue depth grows continuously
3. Error rate exceeds configured threshold (default: 5%)
4. Throughput plateaus while offered load increases

These thresholds are configurable via `SaturationConfig` in
`benchmarks/load_generator.py`.

If no saturation is observed:
```json
{"saturation_point_rps": null, "reason": "No saturation observed within tested workload"}
```

This is a valid result.

## Reproducibility

Every benchmark artifact contains:

| Field | Purpose |
|-------|---------|
| `run_id` | Unique execution identifier (timestamp + random suffix) |
| `timestamp_utc` | When the experiment ran |
| `git.commit` | Git SHA for exact code version |
| `git.branch` | Branch name |
| `git.dirty` | Whether working tree has uncommitted changes |
| `platform` | OS and architecture |
| `python_version` | Python interpreter version |
| `execution_mode` | simulation / gpu / cpu |
| `seed` | Random seed for reproducibility |
| `time_scale` | Simulation time scaling factor |
| `gpu` | GPU hardware info (if available) |
| `config_hash` | Hash of the configuration used |
| `disclaimer` | Explicit statement of measurement category |

Re-running with the same seed and config reproduces simulation results.

## Result Structure

```
benchmarks/results/
├── simulation/         # Cost-model-driven measurements
│   ├── exp1_batching.json
│   ├── exp2_quantization.json
│   ├── ...
│   └── loadtest.json
├── hardware/           # Real GPU measurements
│   └── gpu_benchmark.json
├── plots/              # PNG graphs
│   ├── exp1_batching.png
│   ├── loadtest_latency.png
│   └── ...
└── reports/
    └── benchmark_report.md
```

Simulation results and hardware results are NEVER mixed.

## Load Generator

The concurrent load generator (`benchmarks/load_generator.py`) supports:

- **RPS control**: Token-bucket arrival rate (e.g., 50 RPS = ~20ms interval)
- **Concurrency**: Semaphore-bounded concurrent requests
- **Warmup**: Configurable warmup period excluded from measurements
- **Workload profiles**: Short (~50 tokens), Medium (~200), Long (~500+), Mixed
- **Per-request metrics**: request_id, latency, TTFT, tokens, status, errors

## Honest Reporting

- In `simulation` mode: scheduling, batching, queueing, and caching are
  exercised with real asyncio I/O. GPU compute is modeled.
- In `gpu` mode: all measurements are from actual model inference.
- Every result file carries an explicit disclaimer.
- No result from simulation mode is ever presented as a hardware measurement.
