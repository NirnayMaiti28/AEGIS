"""Async concurrent load generator with proper RPS control.

Supports configurable:
- Target RPS with accurate inter-arrival timing
- Concurrency levels
- Warmup period
- Multiple workload profiles (short/medium/long)
- Per-request telemetry recording
- Saturation detection
"""
from __future__ import annotations
import asyncio, json, os, statistics, time, uuid
from dataclasses import dataclass, field, asdict
from typing import Any

import httpx


# ---------------------------------------------------------------------------
# Workload profiles
# ---------------------------------------------------------------------------

WORKLOAD_PROFILES = {
    "short": {
        "messages": [{"role": "user", "content": "Explain what TCP is."}],
        "max_tokens": 48,
        "description": "Short prompt, ~50 output tokens",
    },
    "medium": {
        "messages": [{"role": "user", "content":
                      "Explain TCP congestion control in detail, including slow start, "
                      "congestion avoidance, fast retransmit, and fast recovery."}],
        "max_tokens": 200,
        "description": "Medium prompt, ~200 output tokens",
    },
    "long": {
        "messages": [{"role": "user", "content":
                      "Write a comprehensive technical explanation of how modern LLM "
                      "inference systems work, covering transformer architecture, KV "
                      "caching, continuous batching, quantization trade-offs (FP16 vs "
                      "INT8 vs INT4), memory bandwidth bottlenecks, prefill vs decode "
                      "phases, speculative decoding, PagedAttention, and the throughput "
                      "vs latency trade-off in dynamic batching. Include concrete "
                      "examples and numerical estimates where possible."}],
        "max_tokens": 512,
        "description": "Long technical prompt, ~500+ output tokens",
    },
    "mixed": {
        "_is_mixed": True,
        "description": "Round-robin mix of short/medium/long prompts",
    },
}


# ---------------------------------------------------------------------------
# Per-request result
# ---------------------------------------------------------------------------

@dataclass
class RequestResult:
    request_id: str
    start_time: float
    end_time: float = 0.0
    status_code: int = 0
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    output_tokens: int = 0
    input_tokens: int = 0
    error: str | None = None
    timeout: bool = False


# ---------------------------------------------------------------------------
# Saturation detection
# ---------------------------------------------------------------------------

@dataclass
class SaturationConfig:
    """Configurable thresholds for saturation detection."""
    slo_ms: float = 2000.0
    p99_slo_factor: float = 1.0        # saturated if p99 > slo * factor
    error_rate_threshold: float = 0.05  # saturated if error_rate > 5%
    queue_growth_threshold: int = 10    # saturated if queue grows by this per interval
    throughput_plateau_pct: float = 0.05  # saturated if throughput grows < 5%

    def to_dict(self) -> dict:
        return asdict(self)


def detect_saturation(levels: dict[str, dict],
                      config: SaturationConfig | None = None) -> dict:
    """Analyze load test results to find saturation point.

    Returns:
        {"saturation_point_rps": <value or null>,
         "reason": <explanation>,
         "criteria": <thresholds used>}
    """
    cfg = config or SaturationConfig()
    sorted_levels = sorted(levels.items(), key=lambda x: float(x[0]))
    prev_throughput = 0.0

    for label, data in sorted_levels:
        reasons = []

        # 1. P99 exceeds SLO
        p99 = data.get("p99_ms")
        if p99 is not None and p99 > cfg.slo_ms * cfg.p99_slo_factor:
            reasons.append(f"P99 ({p99:.1f}ms) exceeds SLO ({cfg.slo_ms}ms)")

        # 2. Error rate above threshold
        error_rate = data.get("error_rate", 0)
        if error_rate > cfg.error_rate_threshold:
            reasons.append(f"Error rate ({error_rate:.2%}) exceeds threshold "
                           f"({cfg.error_rate_threshold:.2%})")

        # 3. Queue depth growing
        queue_end = data.get("queue_depth_end", 0)
        if queue_end and queue_end > cfg.queue_growth_threshold:
            reasons.append(f"Queue depth ({queue_end}) indicates backlog")

        # 4. Throughput plateau
        throughput = data.get("actual_rps", data.get("throughput_rps", 0)) or 0
        if prev_throughput > 0 and throughput > 0:
            growth = (throughput - prev_throughput) / prev_throughput
            target_growth = (float(label) - float(sorted_levels[
                sorted_levels.index((label, data)) - 1][0])) / float(
                    sorted_levels[sorted_levels.index((label, data)) - 1][0])
            if target_growth > 0.1 and growth < cfg.throughput_plateau_pct:
                reasons.append(f"Throughput plateau ({growth:.1%} growth vs "
                               f"{target_growth:.1%} target)")
        prev_throughput = throughput

        if reasons:
            return {
                "saturation_point_rps": float(label),
                "reason": "; ".join(reasons),
                "criteria": cfg.to_dict(),
            }

    return {
        "saturation_point_rps": None,
        "reason": "No saturation observed within tested workload range",
        "criteria": cfg.to_dict(),
    }


# ---------------------------------------------------------------------------
# RPS-controlled async load generator
# ---------------------------------------------------------------------------

def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(q / 100.0 * len(s))))
    return round(s[idx], 2)


async def _fire_request(client: httpx.AsyncClient, url: str, payload: dict,
                        headers: dict, timeout_s: float,
                        request_id: str) -> RequestResult:
    """Send a single request and record all metrics."""
    result = RequestResult(request_id=request_id, start_time=time.perf_counter())
    try:
        resp = await client.post(url, json=payload, headers=headers,
                                 timeout=timeout_s)
        result.end_time = time.perf_counter()
        result.status_code = resp.status_code
        result.latency_ms = (result.end_time - result.start_time) * 1000.0
        if resp.status_code == 200:
            body = resp.json()
            aegis = body.get("aegis", {})
            usage = body.get("usage", {})
            result.ttft_ms = aegis.get("ttft_ms")
            result.output_tokens = usage.get("completion_tokens", 0)
            result.input_tokens = usage.get("prompt_tokens", 0)
        else:
            result.error = f"HTTP {resp.status_code}"
    except httpx.TimeoutException:
        result.end_time = time.perf_counter()
        result.latency_ms = (result.end_time - result.start_time) * 1000.0
        result.timeout = True
        result.error = "timeout"
    except Exception as e:
        result.end_time = time.perf_counter()
        result.latency_ms = (result.end_time - result.start_time) * 1000.0
        result.error = str(e)
    return result


def _get_payload(profile_name: str, index: int) -> dict:
    """Get request payload for the given workload profile."""
    if profile_name == "mixed":
        cycle = ["short", "medium", "long"]
        profile_name = cycle[index % 3]

    profile = WORKLOAD_PROFILES[profile_name]
    return {
        "model": "aegis-auto",
        "messages": profile["messages"],
        "max_tokens": profile["max_tokens"],
        "latency_slo_ms": 30000,
    }


async def run_load_test(
    base_url: str = "http://localhost:8000",
    app: Any = None,
    target_rps: float = 10.0,
    duration_seconds: float = 30.0,
    warmup_seconds: float = 5.0,
    concurrency: int = 10,
    workload: str = "short",
    api_key: str = "dev-aegis-key",
    timeout_s: float = 30.0,
    slo_ms: float = 2000.0,
    prompt_override: str | None = None,
    priority: int = 0,
) -> dict[str, Any]:
    """Run a load test with controlled arrival rate.

    Uses a token-bucket / inter-arrival timing approach:
    For target_rps=50, fires approximately one request every 20ms.
    A semaphore bounds concurrency to prevent unbounded fan-out.
    """
    if app:
        base_url = "http://testserver"
    url = f"{base_url}/v1/chat/completions"
    headers = {"X-API-Key": api_key, "Content-Type": "application/json"}

    interval_s = 1.0 / target_rps if target_rps > 0 else 1.0
    total_seconds = warmup_seconds + duration_seconds
    expected_requests = int(target_rps * total_seconds)

    results: list[RequestResult] = []
    warmup_results: list[RequestResult] = []
    sem = asyncio.Semaphore(concurrency)
    test_start = time.perf_counter()

    async def throttled_request(idx: int, client: httpx.AsyncClient) -> None:
        async with sem:
            payload = _get_payload(workload, idx)
            payload["latency_slo_ms"] = slo_ms
            payload["priority"] = priority
            if prompt_override:
                payload["messages"] = [{"role": "user", "content": f"{prompt_override} {idx}"}]
            rid = f"load-{uuid.uuid4().hex[:8]}"
            r = await _fire_request(client, url, payload, headers, timeout_s, rid)
            elapsed = time.perf_counter() - test_start
            if elapsed < warmup_seconds:
                warmup_results.append(r)
            else:
                results.append(r)

    transport = httpx.ASGITransport(app=app) if app else None
    async with httpx.AsyncClient(transport=transport, base_url=base_url) as client:
        tasks = []
        for i in range(expected_requests):
            scheduled_time = test_start + (i * interval_s)
            now = time.perf_counter()
            delay = scheduled_time - now
            if delay > 0:
                await asyncio.sleep(delay)
            # Check if we've exceeded total duration
            if time.perf_counter() - test_start > total_seconds:
                break
            tasks.append(asyncio.create_task(throttled_request(i, client)))

        # Wait for all in-flight requests to complete
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    return _summarize_results(results, target_rps, duration_seconds, warmup_seconds,
                              concurrency, workload, slo_ms)


def _summarize_results(results: list[RequestResult], target_rps: float,
                       duration_s: float, warmup_s: float,
                       concurrency: int, workload: str,
                       slo_ms: float) -> dict[str, Any]:
    """Compute summary statistics from request results."""
    if not results:
        return {
            "target_rps": target_rps, "actual_rps": 0,
            "request_count": 0, "successful_requests": 0,
            "failed_requests": 0, "timeouts": 0, "http_429s": 0,
            "error_rate": 0, "workload": workload,
            "concurrency": concurrency,
            "duration_seconds": duration_s,
            "warmup_seconds": warmup_s,
        }

    successful = [r for r in results if r.status_code == 200]
    failed = [r for r in results if r.status_code != 200 or r.error]
    timeouts = [r for r in results if r.timeout]
    http_429s = [r for r in results if r.status_code == 429]

    latencies = [r.latency_ms for r in successful]
    all_latencies = [r.latency_ms for r in results]

    # Calculate actual time span of measurement window
    if len(results) >= 2:
        time_span = max(r.start_time for r in results) - min(r.start_time for r in results)
    else:
        time_span = duration_s
    actual_rps = len(results) / max(time_span, 0.001)

    ttft_values = [r.ttft_ms for r in successful if r.ttft_ms is not None]
    total_output = sum(r.output_tokens for r in successful)
    total_input = sum(r.input_tokens for r in successful)

    slo_violations = sum(1 for r in successful if r.latency_ms > slo_ms)

    return {
        "target_rps": target_rps,
        "actual_rps": round(actual_rps, 2),
        "request_count": len(results),
        "successful_requests": len(successful),
        "failed_requests": len(failed),
        "timeouts": len(timeouts),
        "http_429s": len(http_429s),
        "error_rate": round(len(failed) / max(len(results), 1), 4),
        "workload": workload,
        "concurrency": concurrency,
        "duration_seconds": duration_s,
        "warmup_seconds": warmup_s,
        "p50_ms": _percentile(latencies, 50),
        "p95_ms": _percentile(latencies, 95),
        "p99_ms": _percentile(latencies, 99),
        "mean_ms": round(statistics.mean(latencies), 2) if latencies else None,
        "min_ms": round(min(latencies), 2) if latencies else None,
        "max_ms": round(max(latencies), 2) if latencies else None,
        "ttft_p50_ms": _percentile(ttft_values, 50),
        "ttft_p95_ms": _percentile(ttft_values, 95),
        "total_output_tokens": total_output,
        "total_input_tokens": total_input,
        "tokens_per_s": round(total_output / max(time_span, 0.001), 1),
        "slo_ms": slo_ms,
        "slo_violations": slo_violations,
        "slo_violation_rate": round(slo_violations / max(len(successful), 1), 4),
    }


# ---------------------------------------------------------------------------
# In-process load test (uses TestClient, no real HTTP)
# ---------------------------------------------------------------------------

def run_inprocess_load_test(
    client,  # starlette TestClient
    n_requests: int = 100,
    workload: str = "short",
    api_key: str = "bench-key",
    slo_ms: float = 30000.0,
    model: str = "aegis-auto",
    priority: int = 0,
    prompt_override: str | None = None,
) -> dict[str, Any]:
    """Synchronous in-process load test via TestClient (for benchmark framework).

    This runs requests sequentially through the real HTTP stack inside
    TestClient, measuring actual gateway + scheduler + batcher + engine timing.
    """
    headers = {"X-API-Key": api_key}
    lats, fails, tokens = [], 0, 0
    ttfts, output_list = [], []
    status_codes: dict[int, int] = {}
    t0 = time.perf_counter()

    for i in range(n_requests):
        payload = _get_payload(workload, i)
        payload["model"] = model
        payload["priority"] = priority
        payload["latency_slo_ms"] = slo_ms
        if prompt_override:
            payload["messages"] = [{"role": "user", "content": f"{prompt_override} {i}"}]

        r = client.post("/v1/chat/completions", headers=headers, json=payload)
        sc = r.status_code
        status_codes[sc] = status_codes.get(sc, 0) + 1
        if sc == 200:
            body = r.json()
            lats.append(body["aegis"]["latency_ms"])
            tokens += body["usage"]["completion_tokens"]
            if body["aegis"].get("ttft_ms") is not None:
                ttfts.append(body["aegis"]["ttft_ms"])
            output_list.append(body["usage"]["completion_tokens"])
        else:
            fails += 1

    dur = time.perf_counter() - t0
    slo_viols = sum(1 for l in lats if l > slo_ms)
    return {
        "n": n_requests, "failures": fails,
        "error_rate": round(fails / max(n_requests, 1), 4),
        "wall_s": round(dur, 2),
        "throughput_rps": round(n_requests / max(dur, 0.001), 1),
        "tokens": tokens,
        "tokens_per_s": round(tokens / max(dur, 0.001), 1),
        "p50_ms": _percentile(lats, 50),
        "p95_ms": _percentile(lats, 95),
        "p99_ms": _percentile(lats, 99),
        "mean_ms": round(statistics.mean(lats), 1) if lats else None,
        "ttft_p50_ms": _percentile(ttfts, 50),
        "ttft_p95_ms": _percentile(ttfts, 95),
        "slo_ms": slo_ms,
        "slo_violations": slo_viols,
        "status_codes": status_codes,
        "avg_output_tokens": round(statistics.mean(output_list), 1) if output_list else 0,
    }
