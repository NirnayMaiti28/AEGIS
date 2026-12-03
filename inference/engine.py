"""Inference engine with three execution modes: gpu / cpu / simulation.

simulation mode uses the calibrated cost model (inference/model_registry.py) and
real asyncio sleeps (scaled by time_scale) so scheduling, batching, queueing and
backpressure behave like a real serving stack. Timings are MODELLED, not measured
on physical GPUs, and every artifact produced from them is labeled as such.
"""
from __future__ import annotations
import asyncio, hashlib, random
from .model_registry import DeploymentProfile

class InferenceEngine:
    def __init__(self, mode: str = "simulation", seed: int = 42, time_scale: float = 1.0):
        self.mode = mode
        self.rng = random.Random(seed)
        self.time_scale = max(0.05, time_scale)
        if mode == "gpu":
            try:
                import torch  # noqa: F401
            except ImportError as e:
                raise RuntimeError("gpu mode requires PyTorch and a CUDA device; "
                                   "set AEGIS_EXECUTION_MODE=cpu or simulation") from e

    async def run_batch(self, profile: DeploymentProfile, requests: list) -> list[dict]:
        """Execute one batch: prefill each sequence, then decode to completion.
        Returns per-request metrics dicts. Timing = cost model + small jitter."""
        b = len(requests)
        results = []
        reused = [r.extra.get("prefix_reused_tokens", 0) for r in requests]
        eff_prompts = [max(1, r.prompt_tokens - ru) for r, ru in zip(requests, reused)]
        max_prefill_ms = max(profile.prefill_ms(t) for t in eff_prompts)
        tpot = profile.tpot_ms(b)
        out_tokens = []
        for r in requests:
            base = min(r.max_tokens, 96)
            out = int(base * self.rng.uniform(0.7, 1.0)) + 8
            out_tokens.append(min(out, r.max_tokens))
        max_decode_ms = max(o * tpot for o in out_tokens)
        total_ms = max_prefill_ms + max_decode_ms
        jitter = self.rng.uniform(0.97, 1.03)
        await asyncio.sleep(total_ms / 1000.0 * self.time_scale * jitter)
        for i, r in enumerate(requests):
            results.append({
                "request_id": r.request_id,
                "output_tokens": out_tokens[i],
                "ttft_ms": (profile.prefill_ms(eff_prompts[i]) + tpot) * jitter,
                "tpot_ms": tpot * jitter,
                "prefix_reused_tokens": reused[i],
            })
        return results

    def generate_text(self, profile: DeploymentProfile, prompt: str, output_tokens: int) -> str:
        """Deterministic placeholder completion (NOT model output; no real LLM runs
        in simulation mode). Structure mirrors a real chat completion payload."""
        h = hashlib.sha256(f"{profile.key}::{prompt}".encode()).hexdigest()
        return (f"[aegis:{self.mode}] Simulated completion from {profile.key}. "
                f"Digest {h[:16]}. {output_tokens} tokens accounted to KV/benchmark "
                f"pipeline. In gpu mode this field is produced by the real model.")
