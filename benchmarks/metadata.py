"""Benchmark metadata: run IDs, git info, hardware detection, reproducibility.

Every benchmark artifact includes this metadata so experiments can be
reproduced and honestly labeled (simulation vs hardware).
"""
from __future__ import annotations
import hashlib, os, platform, subprocess, sys, time, uuid
from typing import Any


def generate_run_id() -> str:
    """Timestamp + short random suffix, e.g. '2026-10-02T01-23-44Z_a91f'."""
    ts = time.strftime("%Y-%m-%dT%H-%M-%SZ", time.gmtime())
    suffix = uuid.uuid4().hex[:4]
    return f"{ts}_{suffix}"


def git_info() -> dict[str, Any]:
    """Collect git commit SHA, branch, and dirty status. Graceful on failure."""
    info: dict[str, Any] = {"commit": None, "branch": None, "dirty": None}
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stderr=subprocess.DEVNULL).strip()
        info["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, text=True,
            stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True,
            stderr=subprocess.DEVNULL).strip()
        info["dirty"] = bool(status)
    except Exception:
        pass  # git unavailable — fields remain None
    return info


def detect_gpu() -> dict[str, Any]:
    """Detect NVIDIA GPU via nvidia-smi. Returns structured info or empty."""
    gpu: dict[str, Any] = {"available": False, "name": None,
                            "memory_total_mb": None, "memory_free_mb": None,
                            "driver": None, "cuda_version": None}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        if out:
            parts = [p.strip() for p in out.split(",")]
            if len(parts) >= 4:
                gpu["available"] = True
                gpu["name"] = parts[0]
                gpu["memory_total_mb"] = int(float(parts[1]))
                gpu["memory_free_mb"] = int(float(parts[2]))
                gpu["driver"] = parts[3]
    except Exception:
        pass
    # Detect CUDA version
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version",
             "--format=csv,noheader"], text=True,
            stderr=subprocess.DEVNULL, timeout=5).strip()
        # Also try nvcc
        try:
            nvcc_out = subprocess.check_output(
                ["nvcc", "--version"], text=True,
                stderr=subprocess.DEVNULL, timeout=5)
            for line in nvcc_out.split("\n"):
                if "release" in line.lower():
                    gpu["cuda_version"] = line.strip().split("release")[-1].strip().rstrip(",")
                    break
        except Exception:
            pass
    except Exception:
        pass
    return gpu


def gpu_live_metrics() -> dict[str, Any]:
    """Collect live GPU metrics (utilization, temperature, power) via nvidia-smi."""
    metrics: dict[str, Any] = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        if out:
            parts = [p.strip() for p in out.split(",")]
            if len(parts) >= 5:
                metrics["gpu_utilization_pct"] = float(parts[0])
                metrics["memory_utilization_pct"] = float(parts[1])
                metrics["temperature_c"] = float(parts[2])
                try:
                    metrics["power_draw_w"] = float(parts[3])
                    metrics["power_limit_w"] = float(parts[4])
                except ValueError:
                    metrics["power_draw_w"] = None
                    metrics["power_limit_w"] = None
    except Exception:
        pass
    return metrics


def detect_execution_mode() -> str:
    """Determine execution mode: respect env var, auto-detect GPU for 'auto'."""
    mode = os.environ.get("AEGIS_EXECUTION_MODE", "auto").lower()
    if mode == "auto":
        gpu = detect_gpu()
        if gpu["available"]:
            # Check if torch + CUDA are available
            try:
                import torch
                if torch.cuda.is_available():
                    return "gpu"
            except ImportError:
                pass
        return "simulation"
    return mode


def environment_snapshot(execution_mode: str | None = None,
                         seed: int = 42, time_scale: float = 1.0,
                         config: dict | None = None) -> dict[str, Any]:
    """Full environment snapshot for benchmark reproducibility."""
    mode = execution_mode or detect_execution_mode()
    gpu = detect_gpu()
    git = git_info()
    return {
        "run_id": generate_run_id(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "execution_mode": mode,
        "seed": seed,
        "time_scale": time_scale,
        "git": git,
        "gpu": gpu,
        "config_hash": hashlib.sha256(
            str(config).encode()).hexdigest()[:12] if config else None,
        "disclaimer": _disclaimer(mode),
    }


def _disclaimer(mode: str) -> str:
    if mode == "simulation":
        return ("SIMULATION-mode measurements: latencies and throughput are "
                "cost-model driven, not physical GPU benchmarks. Scheduling, "
                "batching, queueing, and caching are exercised with real "
                "asyncio I/O.")
    elif mode == "gpu":
        return "REAL GPU MEASUREMENT: timings are from actual model inference."
    elif mode == "cpu":
        return ("CPU-mode measurements: model runs on CPU, timings are real "
                "but not representative of GPU performance.")
    return f"Execution mode: {mode}"
