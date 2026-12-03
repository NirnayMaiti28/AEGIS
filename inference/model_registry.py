"""Model registry: deployment profiles + calibrated performance cost model."""
from __future__ import annotations
from dataclasses import dataclass
from .quantization import QUANT_SPEEDUP, QUANT_COST, QUALITY_PENALTY, vram_gb

@dataclass
class DeploymentProfile:
    model_id: str
    family: str
    parameter_size_b: float
    quantization: str
    quality_score: float
    vram_gb: float
    prefill_tps: float          # modeled prefill tokens/sec
    decode_tps_single: float    # modeled decode tokens/sec at batch=1
    overhead_ms: float
    cost_per_1k_tokens: float   # relative cost units

    @property
    def key(self) -> str:
        return f"{self.model_id}:{self.quantization}"

    def prefill_ms(self, tokens: int) -> float:
        return tokens / self.prefill_tps * 1000.0 + self.overhead_ms

    def tpot_ms(self, batch_size: int) -> float:
        """Per-request time-per-output-token at a given batch size.
        Aggregate throughput grows sub-linearly with batch (beta=0.55, alpha=0.85),
        so per-request speed degrades as batch grows: the batching trade-off."""
        b = max(1, batch_size)
        agg = self.decode_tps_single * (1.0 + 0.55 * (b - 1) ** 0.85)
        return 1000.0 / (agg / b)

    def estimated_latency_ms(self, prompt_tokens: int, output_tokens: int,
                             batch_size: int = 1, prefix_reuse_tokens: int = 0) -> float:
        prefill = self.prefill_ms(max(1, prompt_tokens - prefix_reuse_tokens))
        decode = output_tokens * self.tpot_ms(batch_size)
        return prefill + decode

class ModelRegistry:
    def __init__(self, models_cfg: dict, mode: str = "simulation"):
        self.mode = mode
        self.profiles: dict[str, DeploymentProfile] = {}
        for mid, m in models_cfg.get("models", {}).items():
            for prof in m.get("profiles", []):
                q = prof["quantization"]
                p_b = float(m["parameter_size_b"])
                speedup = QUANT_SPEEDUP[q]
                decode_single = prof.get("decode_tps_single",
                                         round(220.0 / p_b * speedup, 1))
                self.profiles[f"{mid}:{q}"] = DeploymentProfile(
                    model_id=mid, family=m.get("family", mid.split("-")[0]),
                    parameter_size_b=p_b, quantization=q,
                    quality_score=round(prof.get("quality_score",
                                        m.get("quality_score", 0.8) - QUALITY_PENALTY[q]), 3),
                    vram_gb=prof.get("vram_gb", vram_gb(p_b, q)),
                    prefill_tps=prof.get("prefill_tps", round(decode_single * 12.0, 1)),
                    decode_tps_single=decode_single,
                    overhead_ms=prof.get("overhead_ms", 5.0),
                    cost_per_1k_tokens=round(p_b * QUANT_COST[q], 3),
                )

    def get(self, model_id: str, quantization: str | None = None) -> DeploymentProfile | None:
        if quantization:
            return self.profiles.get(f"{model_id}:{quantization}")
        matches = [p for k, p in self.profiles.items() if p.model_id == model_id]
        return matches[0] if matches else None

    def candidates(self) -> list[DeploymentProfile]:
        return list(self.profiles.values())

    def list_models(self) -> list[dict]:
        out = []
        for p in self.profiles.values():
            out.append({"id": p.key, "object": "model", "owned_by": "aegis",
                        "family": p.family, "parameter_size_b": p.parameter_size_b,
                        "quantization": p.quantization, "quality_score": p.quality_score,
                        "vram_gb": p.vram_gb,
                        "cost_per_1k_tokens": p.cost_per_1k_tokens,
                        "mode": self.mode,
                        "status": "available" if self.mode != "gpu" else "requires_gpu"})
        return out
