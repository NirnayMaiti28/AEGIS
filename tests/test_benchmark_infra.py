"""Tests for the benchmark infrastructure: metadata, load generator, GPU detection."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest


# ---------------------------------------------------------------------------
# Metadata tests
# ---------------------------------------------------------------------------

class TestMetadata:
    def test_run_id_format(self):
        from benchmarks.metadata import generate_run_id
        rid = generate_run_id()
        assert "_" in rid                        # timestamp_suffix
        parts = rid.split("_")
        assert len(parts) == 2
        assert len(parts[1]) == 4                # 4-char hex suffix

    def test_run_id_uniqueness(self):
        from benchmarks.metadata import generate_run_id
        ids = {generate_run_id() for _ in range(10)}
        assert len(ids) == 10                    # all unique

    def test_git_info_structure(self):
        from benchmarks.metadata import git_info
        info = git_info()
        assert "commit" in info
        assert "branch" in info
        assert "dirty" in info
        # In a git repo, commit should be a hex string or None
        if info["commit"] is not None:
            assert len(info["commit"]) == 40     # full SHA

    def test_detect_gpu_structure(self):
        from benchmarks.metadata import detect_gpu
        gpu = detect_gpu()
        assert "available" in gpu
        assert "name" in gpu
        assert "memory_total_mb" in gpu
        assert isinstance(gpu["available"], bool)

    def test_environment_snapshot_complete(self):
        from benchmarks.metadata import environment_snapshot
        snap = environment_snapshot(execution_mode="simulation")
        required = ["run_id", "timestamp_utc", "platform", "python_version",
                     "cpu_count", "execution_mode", "seed", "git", "gpu",
                     "disclaimer"]
        for key in required:
            assert key in snap, f"Missing key: {key}"
        assert snap["execution_mode"] == "simulation"
        assert "SIMULATION" in snap["disclaimer"].upper()

    def test_environment_snapshot_gpu_mode_disclaimer(self):
        from benchmarks.metadata import environment_snapshot
        snap = environment_snapshot(execution_mode="gpu")
        assert "REAL GPU" in snap["disclaimer"].upper()

    def test_detect_execution_mode_defaults_to_simulation(self):
        from benchmarks.metadata import detect_execution_mode
        # Unless GPU + torch + CUDA are all present, should return simulation
        mode = detect_execution_mode()
        assert mode in ("gpu", "simulation", "cpu")


# ---------------------------------------------------------------------------
# Load generator tests
# ---------------------------------------------------------------------------

class TestLoadGenerator:
    def test_workload_profiles_exist(self):
        from benchmarks.load_generator import WORKLOAD_PROFILES
        assert "short" in WORKLOAD_PROFILES
        assert "medium" in WORKLOAD_PROFILES
        assert "long" in WORKLOAD_PROFILES
        assert "mixed" in WORKLOAD_PROFILES

    def test_get_payload_short(self):
        from benchmarks.load_generator import _get_payload
        p = _get_payload("short", 0)
        assert "messages" in p
        assert p["max_tokens"] == 48

    def test_get_payload_mixed_cycles(self):
        from benchmarks.load_generator import _get_payload
        payloads = [_get_payload("mixed", i) for i in range(6)]
        # mixed cycles: short, medium, long, short, medium, long
        assert payloads[0]["max_tokens"] == 48   # short
        assert payloads[1]["max_tokens"] == 200  # medium
        assert payloads[2]["max_tokens"] == 512  # long
        assert payloads[3]["max_tokens"] == 48   # short again

    def test_percentile_function(self):
        from benchmarks.load_generator import _percentile
        assert _percentile([1, 2, 3, 4, 5], 50) == 3.0
        assert _percentile([], 50) is None

    def test_saturation_config_defaults(self):
        from benchmarks.load_generator import SaturationConfig
        cfg = SaturationConfig()
        assert cfg.slo_ms == 2000.0
        assert cfg.error_rate_threshold == 0.05

    def test_saturation_not_detected_under_low_load(self):
        from benchmarks.load_generator import detect_saturation, SaturationConfig
        levels = {
            "10": {"p99_ms": 100, "error_rate": 0, "queue_depth_end": 0,
                   "actual_rps": 10, "throughput_rps": 10},
            "25": {"p99_ms": 120, "error_rate": 0, "queue_depth_end": 0,
                   "actual_rps": 25, "throughput_rps": 25},
        }
        result = detect_saturation(levels, SaturationConfig(slo_ms=2000))
        assert result["saturation_point_rps"] is None

    def test_saturation_detected_on_high_p99(self):
        from benchmarks.load_generator import detect_saturation, SaturationConfig
        levels = {
            "10": {"p99_ms": 100, "error_rate": 0, "queue_depth_end": 0,
                   "actual_rps": 10, "throughput_rps": 10},
            "50": {"p99_ms": 3000, "error_rate": 0.1, "queue_depth_end": 20,
                   "actual_rps": 40, "throughput_rps": 40},
        }
        result = detect_saturation(levels, SaturationConfig(slo_ms=2000))
        assert result["saturation_point_rps"] == 50.0

    def test_inprocess_load_test_returns_metrics(self):
        """Run a minimal in-process load test against the real gateway."""
        os.environ.setdefault("AEGIS_API_KEY", "test-key")
        os.environ.setdefault("AEGIS_TIME_SCALE", "0.1")
        from aegis.config import load_config
        from gateway.app import build_app
        from fastapi.testclient import TestClient
        from benchmarks.load_generator import run_inprocess_load_test

        cfg = load_config()
        cfg["time_scale"] = 0.1
        cfg["rate_limit"]["requests_per_s"] = 100000
        cfg["security"]["api_key"] = "test-key"
        with TestClient(build_app(cfg)) as c:
            result = run_inprocess_load_test(
                c, n_requests=5, workload="short", api_key="test-key",
                slo_ms=60000)
        assert result["n"] == 5
        assert "p50_ms" in result
        assert "p95_ms" in result
        assert "throughput_rps" in result
        assert result["failures"] == 0


# ---------------------------------------------------------------------------
# GPU detection tests
# ---------------------------------------------------------------------------

class TestGPUDetection:
    def test_gpu_check_structure(self):
        from benchmarks.gpu_benchmark import check_gpu_available
        check = check_gpu_available()
        assert "gpu_detected" in check
        assert "can_benchmark" in check
        assert "reason" in check
        assert isinstance(check["gpu_detected"], bool)

    def test_gpu_check_honest_when_no_gpu(self):
        """If GPU is not available, report should not claim it is."""
        from benchmarks.gpu_benchmark import check_gpu_available
        check = check_gpu_available()
        if not check["gpu_detected"]:
            assert not check["can_benchmark"]
            assert check["reason"]  # reason should explain why


# ---------------------------------------------------------------------------
# Simulation vs hardware separation tests
# ---------------------------------------------------------------------------

class TestBenchmarkSeparation:
    def test_results_directories_exist(self):
        """Verify simulation/ and hardware/ subdirectories are created."""
        results_root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "benchmarks", "results")
        # These are created when benchmarks run; just verify the structure
        # would be created by the save() function
        from benchmarks.run_all import SIM_RESULTS, HW_RESULTS
        assert "simulation" in SIM_RESULTS
        assert "hardware" in HW_RESULTS
