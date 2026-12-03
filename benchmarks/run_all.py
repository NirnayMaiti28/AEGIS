"""AEGIS experiment framework — hardened version.

Runs all documented experiments against a live in-process runtime and writes
JSON results + PNG graphs to benchmarks/results/{simulation,hardware}/.

HONESTY: in simulation mode all latencies/throughputs are driven by the
calibrated cost model, not physical GPUs. Every artifact is labeled as such.
Results from real GPU inference are stored separately and labeled
REAL GPU MEASUREMENT.

Run:
    python -m benchmarks.run_all
    python -m benchmarks.run_all --only exp1
    python -m benchmarks.run_all --only gpu
"""
import os, sys, json, time, asyncio, argparse, statistics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("AEGIS_API_KEY", "bench-key")
os.environ.setdefault("AEGIS_TIME_SCALE", "0.1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fastapi.testclient import TestClient
from aegis.config import load_config
from gateway.app import build_app
from benchmarks.metadata import environment_snapshot, generate_run_id
from benchmarks.load_generator import (
    run_inprocess_load_test, run_load_test, detect_saturation, SaturationConfig,
    WORKLOAD_PROFILES,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

RESULTS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
SIM_RESULTS = os.path.join(RESULTS_ROOT, "simulation")
HW_RESULTS = os.path.join(RESULTS_ROOT, "hardware")
PLOTS_DIR = os.path.join(RESULTS_ROOT, "plots")
REPORTS_DIR = os.path.join(RESULTS_ROOT, "reports")
for d in (SIM_RESULTS, HW_RESULTS, PLOTS_DIR, REPORTS_DIR):
    os.makedirs(d, exist_ok=True)

# Also keep legacy flat results for backward compat
os.makedirs(RESULTS_ROOT, exist_ok=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def pct(values, q):
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s)-1, int(q/100*len(s)))], 1)


def make_client(overrides=None):
    cfg = load_config()
    cfg["time_scale"] = 0.1
    cfg["rate_limit"]["requests_per_s"] = 100000
    cfg["rate_limit"]["tokens_per_s"] = 10**9
    cfg["rate_limit"]["max_concurrent"] = 1000
    cfg["security"]["api_key"] = "bench-key"
    cfg.update(overrides or {})
    return TestClient(build_app(cfg))


H = {"X-API-Key": "bench-key"}
PROMPTS = [f"Explain topic {i} in distributed systems" for i in range(24)]


def env(cfg_overrides=None):
    """Generate environment snapshot for this experiment."""
    return environment_snapshot(
        execution_mode="simulation", seed=42, time_scale=0.1,
        config=cfg_overrides)


def save(name, exp, config, results, graphs=None, subdir="simulation"):
    """Write experiment results to JSON."""
    target_dir = SIM_RESULTS if subdir == "simulation" else HW_RESULTS
    doc = {"experiment": exp, "environment": env(config),
           "config": config, "results": results,
           "graphs": graphs or [],
           "limitations": [],
           "conclusion": ""}
    path = os.path.join(target_dir, f"{name}.json")
    with open(path, "w") as f:
        json.dump(doc, f, indent=2, default=str)
    # Also write to legacy flat path for backward compat
    legacy = os.path.join(RESULTS_ROOT, f"{name}.json")
    with open(legacy, "w") as f:
        json.dump(doc, f, indent=2, default=str)
    print(f"  [benchmarks] wrote {path}")
    return doc


def chart(fname, title, series, xlabel, ylabel, subdir="plots"):
    """Generate a PNG chart."""
    target_dir = PLOTS_DIR
    plt.figure(figsize=(8, 5))
    for label, xs, ys in series:
        plt.plot(xs, ys, marker="o", label=label, linewidth=2)
    plt.title(title, fontsize=12, fontweight="bold")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    p = os.path.join(target_dir, fname)
    plt.savefig(p, dpi=150)
    plt.close()
    # Also save to legacy flat path
    plt.figure(figsize=(8, 5))
    for label, xs, ys in series:
        plt.plot(xs, ys, marker="o", label=label, linewidth=2)
    plt.title(title, fontsize=12, fontweight="bold")
    plt.xlabel(xlabel); plt.ylabel(ylabel)
    plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
    legacy = os.path.join(RESULTS_ROOT, fname)
    plt.savefig(legacy, dpi=150); plt.close()
    return fname


# ---------------------------------------------------------------------------
# Experiment 1: Static vs Dynamic Batching (CONCURRENT)
# ---------------------------------------------------------------------------

def exp1_batching():
    """E1: Compare static (batch=1) vs dynamic (batch=8) batching.
    Uses concurrent requests to properly exercise batch formation."""
    print("[E1] Static vs dynamic batching...")
    out = {}
    for label, bs, wait in [("static(b=1)", 1, 0), ("dynamic(b=8)", 8, 20)]:
        cfg = {"batching": {"max_batch_size": bs, "max_wait_ms": wait,
                            "max_tokens": 4096}}
        with make_client(cfg) as c:
            # Fire concurrent requests to force batch formation
            out[label] = asyncio.run(run_load_test(
                app=c.app, target_rps=20, duration_seconds=4.0, warmup_seconds=0.0,
                concurrency=20, workload="short", slo_ms=60000,
                prompt_override=f"Explain distributed systems concept"))
            # Rename actual_rps to throughput_rps for compatibility with the charting code
            out[label]["throughput_rps"] = out[label]["actual_rps"]
    # Compute batch stats from the runtime
    g = chart("exp1_batching.png",
              "E1: Static vs Dynamic Batching (simulation)",
              [("throughput (rps)", ["static(b=1)", "dynamic(b=8)"],
                [out["static(b=1)"]["throughput_rps"],
                 out["dynamic(b=8)"]["throughput_rps"]]),
               ("p95 latency (ms)", ["static(b=1)", "dynamic(b=8)"],
                [out["static(b=1)"]["p95_ms"] or 0,
                 out["dynamic(b=8)"]["p95_ms"] or 0])],
              "policy", "value")

    # Conclusion based on measured data
    s_tput = out["static(b=1)"]["throughput_rps"]
    d_tput = out["dynamic(b=8)"]["throughput_rps"]
    s_p95 = out["static(b=1)"]["p95_ms"] or 0
    d_p95 = out["dynamic(b=8)"]["p95_ms"] or 0
    if d_tput > s_tput:
        conclusion = (f"Dynamic batching increased throughput by "
                      f"{((d_tput - s_tput) / max(s_tput, 0.1)) * 100:.1f}% "
                      f"while P95 latency changed from {s_p95:.1f}ms to {d_p95:.1f}ms.")
    else:
        conclusion = ("Dynamic batching did not improve throughput in this "
                      "configuration — sequential request arrival may prevent "
                      "meaningful batch formation.")

    doc = save("exp1_batching", "static vs dynamic batching",
               {"requests": 80, "compare": "max_batch_size 1 vs 8, wait 0 vs 20ms"},
               out, [g])
    doc["conclusion"] = conclusion
    # Re-save with conclusion
    save("exp1_batching", "static vs dynamic batching",
         {"requests": 80, "compare": "max_batch_size 1 vs 8, wait 0 vs 20ms"},
         {**out, "conclusion": conclusion}, [g])


# ---------------------------------------------------------------------------
# Experiment 2: Quantization Comparison
# ---------------------------------------------------------------------------

def exp2_quantization():
    """E2: FP16 vs INT8 vs INT4 — mistral-7b (simulation cost model)."""
    print("[E2] Quantization comparison...")
    out = {}
    for q in ["FP16", "INT8", "INT4"]:
        with make_client() as c:
            r = run_inprocess_load_test(
                c, n_requests=40, workload="medium", model=f"mistral-7b:{q}",
                slo_ms=60000)
            reg = c.get("/v1/models").json()["data"]
            vram = next(m["vram_gb"] for m in reg if m["id"] == f"mistral-7b:{q}")
            r["vram_gb"] = vram
            out[q] = r

    g = chart("exp2_quantization.png",
              "E2: FP16 vs INT8 vs INT4 — mistral-7b (simulation)",
              [(q, [q], [out[q]["tokens_per_s"]]) for q in out],
              "precision", "tokens/s")
    save("exp2_quantization", "FP16 vs INT8 vs INT4",
         {"model": "mistral-7b", "requests": 40}, out, [g])


# ---------------------------------------------------------------------------
# Experiment 3: Scheduler Comparison (FIFO vs Priority vs SLO)
# ---------------------------------------------------------------------------

def exp3_scheduling():
    """E3: Compare all three scheduling policies under identical workload."""
    print("[E3] Scheduler comparison...")
    out = {}
    for policy in ["fifo", "priority", "slo"]:
        with make_client({"scheduler": {"policy": policy}}) as c:
            out[policy] = run_inprocess_load_test(
                c, n_requests=80, workload="short", slo_ms=2500,
                prompt_override=f"Topic in scheduling {policy}")

    g = chart("exp3_scheduling.png",
              "E3: FIFO vs Priority vs SLO-aware scheduling (simulation)",
              [(p, [p], [out[p]["p95_ms"] or 0]) for p in out],
              "policy", "p95 latency (ms)")

    # Aging test: verify starvation prevention
    aging_result = _test_aging_prevents_starvation()

    save("exp3_scheduling", "Scheduler policy comparison",
         {"requests": 80, "slo_ms": 2500, "policies": list(out.keys())},
         {**out, "aging_test": aging_result}, [g])


def _test_aging_prevents_starvation() -> dict:
    """Verify that aging prevents starvation of low-priority requests."""
    from aegis.telemetry import InferenceRequest
    from scheduler.scheduler import RequestScheduler
    import time as _time

    s = RequestScheduler(policy="slo", aging_factor=1000.0, slo_urgency_weight=0.0)
    old = InferenceRequest(model="test", messages=[{"role": "user", "content": "old"}],
                           priority=0)
    s.enqueue(old)
    _time.sleep(0.05)
    for _ in range(20):
        r = InferenceRequest(model="test", messages=[{"role": "user", "content": "new"}],
                             priority=9)
        s.enqueue(r)
    first = s.dequeue(0.01)
    return {
        "test": "aging_prevents_starvation",
        "old_request_dequeued_first": first is old,
        "queue_size_after": s.depth(),
        "conclusion": "Aging successfully promoted the aged low-priority request "
                      "ahead of 20 high-priority arrivals." if first is old else
                      "UNEXPECTED: aging did not prevent starvation.",
    }


# ---------------------------------------------------------------------------
# Experiment 4: Cache Effectiveness
# ---------------------------------------------------------------------------

def exp4_cache():
    """E4: Measure cache hit/miss performance and token savings."""
    print("[E4] Cache experiment...")
    out = {}
    with make_client({"caches": {"response": {"max_entries": 512, "ttl_s": 300,
                                              "redis_url": None},
                                  "prefix": {"max_entries": 256},
                                  "kv": {"num_blocks": 512,
                                         "block_size_tokens": 16}}}) as c:
        # First pass: all misses (cold)
        out["cold_pass"] = run_inprocess_load_test(
            c, n_requests=48, workload="short", slo_ms=60000)
        # Second pass: identical payloads = cache hits
        out["warm_pass"] = run_inprocess_load_test(
            c, n_requests=48, workload="short", slo_ms=60000)
        # Get cache snapshots
        caches = c.get("/api/caches").json()
        out["response_cache"] = caches["response"]
        out["prefix_cache"] = caches["prefix"]
        out["kv_cache"] = caches["kv"]

    # Analysis
    cold_mean = out["cold_pass"].get("mean_ms", 0) or 0
    warm_mean = out["warm_pass"].get("mean_ms", 0) or 0
    out["analysis"] = {
        "cold_request_latency_ms": cold_mean,
        "warm_request_latency_ms": warm_mean,
        "cache_hit_rate": out["response_cache"].get("hit_rate", 0),
        "cache_entries": out["response_cache"].get("entries_memory", 0),
        "inference_calls_avoided": out["response_cache"].get("saved_inference_requests", 0),
        "prefix_tokens_saved": out["prefix_cache"].get("tokens_saved", 0),
        "layer_distinction": {
            "response_cache": "Exact request hash → full response (avoids all inference)",
            "prefix_cache": "Shared prompt prefix → reuse computed KV state (reduces prefill)",
            "kv_cache": "Per-sequence block pool → avoids recomputation (within a request)",
        },
    }

    save("exp4_cache", "cache vs no cache",
         {"requests": "48 unique payloads, replayed"}, out)


# ---------------------------------------------------------------------------
# Experiment 5: Worker Scaling
# ---------------------------------------------------------------------------

def exp5_workers():
    """E5: 1 vs 3 workers throughput comparison."""
    print("[E5] Worker scaling...")
    out = {}
    full = load_config()["workers"]
    for label, n in [("1_worker", 1), ("3_workers", 3)]:
        with make_client({"workers": full[:n]}) as c:
            out[label] = run_inprocess_load_test(
                c, n_requests=80, workload="short", slo_ms=60000,
                prompt_override="Worker scaling test")
    g = chart("exp5_workers.png",
              "E5: 1 vs 3 Workers (simulation)",
              [(k, [k], [out[k]["throughput_rps"]]) for k in out],
              "pool size", "throughput (rps)")
    save("exp5_workers", "single vs multiple workers",
         {"requests": 80, "worker_pools": [1, 3]}, out, [g])


# ---------------------------------------------------------------------------
# Experiment 6: Worker Failure & Recovery Timeline
# ---------------------------------------------------------------------------

def exp6_worker_failure():
    """E6: Kill a worker under load, measure detection/reroute/recovery."""
    print("[E6] Worker failure experiment...")
    with make_client() as c:
        timeline = {}

        # Phase 1: Normal operation
        timeline["t0_normal"] = {"event": "baseline_traffic", "time": time.time()}
        baseline = run_inprocess_load_test(
            c, n_requests=20, workload="short", slo_ms=60000,
            prompt_override="pre-failure request")
        timeline["t1_baseline_complete"] = {"event": "baseline_complete",
                                             "time": time.time(),
                                             "result": baseline}

        # Phase 2: Kill worker
        workers_before = c.get("/workers").json()["workers"]
        healthy_before = [w for w in workers_before if w["status"] == "HEALTHY"]
        target = healthy_before[0]["worker_id"]

        timeline["t2_kill"] = {"event": "worker_killed", "time": time.time(),
                               "worker_id": target}
        kill_resp = c.post(f"/admin/workers/{target}/kill", headers=H)
        timeline["t2_kill"]["response"] = kill_resp.json()

        # Phase 3: Verify detection
        workers_after = c.get("/workers").json()["workers"]
        detected = any(w["worker_id"] == target and w["status"] == "DOWN"
                       for w in workers_after)
        timeline["t3_detected"] = {"event": "failure_detected", "time": time.time(),
                                    "worker_down": detected}

        # Phase 4: Traffic continues (rerouted)
        timeline["t4_reroute_start"] = {"event": "reroute_traffic", "time": time.time()}
        rerouted = run_inprocess_load_test(
            c, n_requests=20, workload="short", slo_ms=60000,
            prompt_override="post-failure rerouted request")
        timeline["t4_reroute_complete"] = {"event": "reroute_complete",
                                            "time": time.time(),
                                            "result": rerouted}

        # Phase 5: Recovery
        timeline["t5_recover"] = {"event": "worker_recovered", "time": time.time(),
                                   "worker_id": target}
        recover_resp = c.post(f"/admin/workers/{target}/recover", headers=H)
        timeline["t5_recover"]["response"] = recover_resp.json()

        # Phase 6: Post-recovery
        workers_recovered = c.get("/workers").json()["workers"]
        recovered = any(w["worker_id"] == target and w["status"] == "HEALTHY"
                        for w in workers_recovered)
        timeline["t6_verified"] = {"event": "recovery_verified", "time": time.time(),
                                    "worker_healthy": recovered}

        post_recovery = run_inprocess_load_test(
            c, n_requests=20, workload="short", slo_ms=60000,
            prompt_override="post-recovery request")
        timeline["t7_post_recovery"] = {"event": "post_recovery_complete",
                                         "time": time.time(),
                                         "result": post_recovery}

        # Summary
        t_kill = timeline["t2_kill"]["time"]
        t_detect = timeline["t3_detected"]["time"]
        t_recover = timeline["t5_recover"]["time"]
        t_verified = timeline["t6_verified"]["time"]

        summary = {
            "failure_detection_time_s": round(t_detect - t_kill, 3),
            "rerouting_successful": rerouted["failures"] == 0,
            "requests_during_failure": rerouted["n"],
            "requests_failed_during_reroute": rerouted["failures"],
            "recovery_time_s": round(t_verified - t_recover, 3),
            "post_recovery_healthy": recovered,
            "baseline_p95_ms": baseline.get("p95_ms"),
            "rerouted_p95_ms": rerouted.get("p95_ms"),
            "post_recovery_p95_ms": post_recovery.get("p95_ms"),
        }

    save("exp6_worker_failure", "worker failure and recovery",
         {"scenario": "kill worker under load, verify detection/reroute/recovery"},
         {"timeline": timeline, "summary": summary})


# ---------------------------------------------------------------------------
# Experiment 7: Backpressure
# ---------------------------------------------------------------------------

def exp7_backpressure():
    """E7: Overload the system, verify admission control and recovery."""
    print("[E7] Backpressure experiment...")
    with make_client({"queue": {"max_depth": 20}}) as c:
        # Phase 1: Normal load
        normal = run_inprocess_load_test(
            c, n_requests=15, workload="short", slo_ms=60000,
            prompt_override="normal load")

        # Phase 2: Overload (tight queue + many requests)
        overload = run_inprocess_load_test(
            c, n_requests=60, workload="short", slo_ms=500,
            prompt_override="overload")

        # Phase 3: Recovery (reduced load)
        recovery = run_inprocess_load_test(
            c, n_requests=15, workload="short", slo_ms=60000,
            prompt_override="recovery load")

        overview = c.get("/api/overview").json()

    save("exp7_backpressure", "backpressure and admission control",
         {"queue_max_depth": 20, "overload_requests": 60, "slo_ms": 500},
         {
             "normal_phase": normal,
             "overload_phase": overload,
             "recovery_phase": recovery,
             "overview_post_test": overview,
             "analysis": {
                 "rejections_during_overload": overload.get("status_codes", {}).get(429, 0),
                 "error_rate_during_overload": overload["error_rate"],
                 "system_recovered": recovery["error_rate"] == 0,
                 "queue_depth_end": overview.get("queue_depth", 0),
             },
         })


# ---------------------------------------------------------------------------
# Experiment 8: KV Cache Stress
# ---------------------------------------------------------------------------

def exp8_kv_cache():
    """E8: Stress KV cache — eviction, fragmentation, OOM behavior."""
    print("[E8] KV cache stress...")
    from aegis.cache.kv_cache import KVCacheManager
    from aegis.errors import GPUOOMError

    # Small pool to force eviction
    kv = KVCacheManager(num_blocks=16, block_size_tokens=16)
    events = []

    # Phase 1: Fill cache
    for i in range(12):
        try:
            blocks = kv.allocate(f"seq-{i}", 20)  # ~2 blocks each
            events.append({"action": "allocate", "seq": f"seq-{i}",
                           "blocks": len(blocks), "util": kv.utilization()})
        except GPUOOMError:
            events.append({"action": "oom", "seq": f"seq-{i}",
                           "util": kv.utilization()})

    frag_at_full = kv.internal_fragmentation()
    snap_full = kv.snapshot()

    # Phase 2: Release some
    for i in range(4):
        freed = kv.release(f"seq-{i}")
        events.append({"action": "release", "seq": f"seq-{i}",
                       "freed": freed, "util": kv.utilization()})

    snap_partial = kv.snapshot()

    # Phase 3: Large allocation (causes eviction)
    try:
        blocks = kv.allocate("big-seq", 80)  # 5 blocks
        events.append({"action": "allocate_large", "seq": "big-seq",
                       "blocks": len(blocks), "util": kv.utilization()})
    except GPUOOMError:
        events.append({"action": "oom_large", "seq": "big-seq",
                       "util": kv.utilization()})

    snap_final = kv.snapshot()

    save("exp8_kv_cache", "KV cache stress test",
         {"num_blocks": 16, "block_size_tokens": 16},
         {
             "events": events,
             "snapshots": {
                 "at_full_load": snap_full,
                 "after_partial_release": snap_partial,
                 "after_large_allocation": snap_final,
             },
             "fragmentation_at_full_load": round(frag_at_full, 4),
             "final_stats": snap_final,
         })


# ---------------------------------------------------------------------------
# Load Test with Saturation Detection
# ---------------------------------------------------------------------------

def loadtest():
    """Multi-level load test with saturation detection."""
    print("[LoadTest] Running load test...")
    rows = {}
    rps_levels = ["10", "25", "50", "100"]

    for rps_target in rps_levels:
        n = int(float(rps_target) * 3)  # 3s of target load
        with make_client() as c:
            rows[rps_target] = run_inprocess_load_test(
                c, n_requests=n, workload="short", slo_ms=2000,
                prompt_override=f"Load test at {rps_target} RPS")
            ov = c.get("/api/overview").json()
            rows[rps_target]["queue_depth_end"] = ov["queue_depth"]
            rows[rps_target]["gpu_utilization_avg"] = ov["gpu_utilization_avg"]
            rows[rps_target]["actual_rps"] = rows[rps_target]["throughput_rps"]

    xs = rps_levels
    g1 = chart("loadtest_latency.png",
               "Load Test: Latency vs Offered RPS (simulation)",
               [("p50 ms", xs, [rows[x]["p50_ms"] or 0 for x in xs]),
                ("p95 ms", xs, [rows[x]["p95_ms"] or 0 for x in xs]),
                ("p99 ms", xs, [rows[x]["p99_ms"] or 0 for x in xs])],
               "offered RPS", "latency (ms)")

    g2 = chart("loadtest_throughput.png",
               "Load Test: Throughput vs Offered RPS (simulation)",
               [("actual rps", xs, [rows[x]["throughput_rps"] for x in xs])],
               "offered RPS", "throughput (rps)")

    g3 = chart("loadtest_errors.png",
               "Load Test: Error Rate vs Offered RPS (simulation)",
               [("error rate", xs, [rows[x]["error_rate"] for x in xs])],
               "offered RPS", "error rate")

    # Saturation detection
    sat_config = SaturationConfig(slo_ms=2000.0)
    saturation = detect_saturation(rows, sat_config)

    save("loadtest", "load test with saturation detection",
         {"rps_levels": rps_levels, "duration_per_level_s": 3,
          "saturation_config": sat_config.to_dict()},
         {"levels": rows, "saturation": saturation},
         [g1, g2, g3])


# ---------------------------------------------------------------------------
# GPU Benchmark (real hardware)
# ---------------------------------------------------------------------------

def gpu_benchmark():
    """Run real GPU inference benchmark if hardware is available."""
    print("[GPU] Checking GPU availability...")
    from benchmarks.gpu_benchmark import check_gpu_available, run_real_model_benchmark

    check = check_gpu_available()
    if not check["can_benchmark"]:
        result = {
            "status": "unavailable",
            "reason": check["reason"],
            "gpu_info": check["gpu_info"],
            "label": "GPU benchmark skipped — hardware not available",
        }
        save("gpu_benchmark", "real GPU inference", {}, result, subdir="hardware")
        print(f"  [GPU] Skipped: {check['reason']}")
        return

    print("  [GPU] Running real model benchmark...")
    results = run_real_model_benchmark(max_new_tokens=64)
    save("gpu_benchmark", "real GPU inference",
         {"model": results.get("model_id"), "label": "REAL GPU MEASUREMENT"},
         results, subdir="hardware")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ALL_EXPERIMENTS = {
    "exp1": ("Static vs Dynamic Batching", exp1_batching),
    "exp2": ("Quantization Comparison", exp2_quantization),
    "exp3": ("Scheduler Comparison", exp3_scheduling),
    "exp4": ("Cache Effectiveness", exp4_cache),
    "exp5": ("Worker Scaling", exp5_workers),
    "exp6": ("Worker Failure & Recovery", exp6_worker_failure),
    "exp7": ("Backpressure", exp7_backpressure),
    "exp8": ("KV Cache Stress", exp8_kv_cache),
    "loadtest": ("Load Test + Saturation", loadtest),
    "gpu": ("GPU Benchmark (real hardware)", gpu_benchmark),
}


def generate_report():
    """Generate a summary report from all experiment results."""
    report = ["# AEGIS Benchmark Report", "",
              f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}", ""]

    for subdir in [SIM_RESULTS, HW_RESULTS]:
        label = "Simulation" if "simulation" in subdir else "Hardware"
        report.append(f"## {label} Results\n")
        for f in sorted(os.listdir(subdir)):
            if not f.endswith(".json"):
                continue
            try:
                with open(os.path.join(subdir, f)) as fh:
                    data = json.load(fh)
                report.append(f"### {data.get('experiment', f)}")
                report.append(f"- **Mode**: {data.get('environment', {}).get('execution_mode', 'N/A')}")
                report.append(f"- **Run ID**: {data.get('environment', {}).get('run_id', 'N/A')}")
                if data.get("conclusion"):
                    report.append(f"- **Conclusion**: {data['conclusion']}")
                report.append("")
            except Exception:
                continue

    report_path = os.path.join(REPORTS_DIR, "benchmark_report.md")
    with open(report_path, "w") as f:
        f.write("\n".join(report))
    print(f"  [report] wrote {report_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AEGIS Benchmark Framework")
    ap.add_argument("--only", default=None,
                    help="Run only this experiment (e.g., exp1, loadtest, gpu)")
    ap.add_argument("--list", action="store_true", help="List available experiments")
    args = ap.parse_args()

    if args.list:
        for key, (name, _) in ALL_EXPERIMENTS.items():
            print(f"  {key:12s}  {name}")
        sys.exit(0)

    print("=" * 60)
    print("AEGIS Benchmark Framework")
    print("=" * 60)

    for name, (desc, fn) in ALL_EXPERIMENTS.items():
        if args.only and args.only != name:
            continue
        print(f"\n{'='*60}")
        print(f"  {name}: {desc}")
        print(f"{'='*60}")
        t = time.time()
        try:
            fn()
        except Exception as e:
            print(f"  [ERROR] {name} failed: {e}")
            import traceback
            traceback.print_exc()
        print(f"  [{name}] completed in {time.time()-t:.1f}s")

    # Generate summary report
    generate_report()
    print(f"\nAll experiments complete. Results in {RESULTS_ROOT}/")
