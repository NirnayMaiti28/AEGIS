# AEGIS Demo Script

**Duration**: 5–7 minutes
**Prerequisites**: `pip install -r requirements.txt`, `export AEGIS_API_KEY=dev-aegis-key`

---

## 1. Normal Inference (~1 min)

> Show the complete request lifecycle: gateway → router → scheduler → worker → response.

```bash
# Start the server
python -m gateway.main
# In another terminal:
curl -s -X POST localhost:8000/v1/chat/completions \
  -H "X-API-Key: dev-aegis-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "aegis-auto",
    "messages": [{"role": "user", "content": "Explain TCP congestion control"}],
    "max_tokens": 64,
    "latency_slo_ms": 2000
  }' | python -m json.tool
```

**Point out in the response:**
- `aegis.request_id` — unique per request
- `aegis.trace_id` — for distributed tracing
- `aegis.worker_id` — which GPU worker handled this
- `aegis.execution_mode` — "simulation" (honest labeling)
- `aegis.ttft_ms` — time to first token
- `aegis.slo_met` — whether SLO was achieved
- `usage.prompt_tokens` / `completion_tokens` — token accounting

**Show the lifecycle:**
```bash
# Replace REQUEST_ID with the actual request_id from above
curl -s localhost:8000/api/requests/REQUEST_ID/lifecycle | python -m json.tool
```

This shows every stage: RECEIVED → VALIDATED → CLASSIFIED → CACHE_CHECK →
MODEL_SELECTED → QUEUED → BATCHED → PREFILL → DECODE → POSTPROCESS → COMPLETED.

---

## 2. Dynamic Batching (~1 min)

> Show that concurrent requests form batches.

```bash
# Fire several requests simultaneously
for i in 1 2 3 4 5; do
  curl -s -X POST localhost:8000/v1/chat/completions \
    -H "X-API-Key: dev-aegis-key" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"aegis-auto\",
         \"messages\":[{\"role\":\"user\",\"content\":\"Topic $i in systems\"}],
         \"max_tokens\":32}" &
done
wait
```

**Then check batch stats:**
```bash
curl -s localhost:8000/api/scheduler | python -m json.tool
```

Point out: `batching.batches_formed`, `batching.avg_batch_size`,
`batching.max_batch_size_seen`.

---

## 3. Observability (~1 min)

> Show the built-in dashboard and metrics.

**Dashboard**: Open `http://localhost:8000/` in a browser.

The dashboard shows:
- System mode (simulation/gpu)
- Requests per second
- P50/P95/P99 latency
- Error rate and SLO compliance
- Queue depth
- GPU utilization per worker
- Cache hit rates
- Worker health status
- Live telemetry

**Prometheus metrics**:
```bash
curl -s localhost:8000/metrics | head -20
```

**If Docker Compose is running**, open Grafana at `http://localhost:3000`
and load the Aegis overview dashboard.

---

## 4. Worker Failure & Recovery (~1 min)

> Kill a worker under load, show detection, rerouting, and recovery.

```bash
# Check healthy workers
curl -s localhost:8000/workers | python -m json.tool

# Kill gpu-01
curl -s -X POST localhost:8000/admin/workers/gpu-01/kill \
  -H "X-API-Key: dev-aegis-key" | python -m json.tool

# Verify it's DOWN
curl -s localhost:8000/workers | python -m json.tool

# Traffic still works — rerouted to remaining workers
curl -s -X POST localhost:8000/v1/chat/completions \
  -H "X-API-Key: dev-aegis-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"aegis-auto",
       "messages":[{"role":"user","content":"Post-failure request"}],
       "max_tokens":32}' | python -m json.tool

# Recover the worker
curl -s -X POST localhost:8000/admin/workers/gpu-01/recover \
  -H "X-API-Key: dev-aegis-key" | python -m json.tool

# Verify it's HEALTHY again
curl -s localhost:8000/workers | python -m json.tool
```

**Talk about:**
- Heartbeat timeout mechanism (15s default)
- Automatic deregistration
- Request requeue with bounded retries (3×)
- Structured error if no workers available (503)
- Recovery: worker re-registers, rejoins routing pool

---

## 5. Cache Hit (~30 sec)

> Send the same request twice, show cache hit.

```bash
# First request (cache miss — runs inference)
curl -s -X POST localhost:8000/v1/chat/completions \
  -H "X-API-Key: dev-aegis-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"aegis-auto",
       "messages":[{"role":"user","content":"What is TCP?"}],
       "max_tokens":32}' | python -m json.tool

# Second identical request (cache hit — instant)
curl -s -X POST localhost:8000/v1/chat/completions \
  -H "X-API-Key: dev-aegis-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"aegis-auto",
       "messages":[{"role":"user","content":"What is TCP?"}],
       "max_tokens":32}' | python -m json.tool
```

**Point out**: `aegis.cached: true` and latency drops to <1ms.

```bash
curl -s localhost:8000/api/caches | python -m json.tool
```

Show: `response.hit_rate`, `response.saved_inference_requests`, `prefix.tokens_saved`.

---

## 6. Load & SLO Violations (~1 min)

> Increase load, show queue growth, latency increase, SLO violations.

```bash
# Run the benchmark framework
python -m benchmarks.run_all --only loadtest
```

**Or show the dashboard** while load is running — queue depth rises,
P99 increases, SLO violations appear.

**Show results:**
```bash
cat benchmarks/results/simulation/loadtest.json | python -m json.tool
```

Point out:
- Increasing latency with RPS
- Saturation detection result
- Queue depth at each level
- Error rate progression

---

## 7. Benchmark Results (~1 min)

> Show the experiment data that backs up every design claim.

```bash
# List all experiments
python -m benchmarks.run_all --list

# Show a specific result
cat benchmarks/results/simulation/exp1_batching.json | python -m json.tool
cat benchmarks/results/simulation/exp3_scheduling.json | python -m json.tool
cat benchmarks/results/simulation/exp6_worker_failure.json | python -m json.tool
```

**Show graphs** in `benchmarks/results/plots/`:
- `exp1_batching.png` — throughput vs policy
- `loadtest_latency.png` — latency vs RPS

---

## Closing Statement

> "Aegis demonstrates how inference workloads can be scheduled, optimized,
> monitored, and recovered under resource and reliability constraints.
> Every benchmark number is produced by the running system — never
> hand-written. In simulation mode, the serving infrastructure (scheduling,
> batching, queueing, caching) is exercised with real I/O; GPU compute is
> modeled. The system is designed so the inference engine can be swapped
> for vLLM or TensorRT-LLM without changing the orchestration layer."
