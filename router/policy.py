"""Intelligent model router: quality/latency/cost/load scoring + SLO-aware feasibility."""
from __future__ import annotations
import sys
sys.path.insert(0, "..")
from inference.model_registry import ModelRegistry, DeploymentProfile

DEFAULT_WEIGHTS = {"quality": 1.0, "latency": 1.0, "cost": 0.4, "load": 0.6}

class ModelRouter:
    def __init__(self, registry: ModelRegistry, weights: dict | None = None):
        self.registry = registry
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}

    def score(self, p: DeploymentProfile, prompt_tokens: int, output_tokens: int,
              queue_depth: int, slo_ms: float) -> dict:
        w = self.weights
        est_latency = p.estimated_latency_ms(prompt_tokens, output_tokens, batch_size=2)
        est_cost = (prompt_tokens + output_tokens) / 1000.0 * p.cost_per_1k_tokens
        load_norm = min(1.0, queue_depth / 50.0)
        lat_norm = min(1.0, est_latency / max(slo_ms, 1.0))
        cost_norm = min(1.0, est_cost / 50.0)
        total = (w["quality"] * p.quality_score
                 - w["latency"] * lat_norm
                 - w["cost"] * cost_norm
                 - w["load"] * load_norm)
        return {"model": p.key, "score": round(total, 4), "quality": p.quality_score,
                "estimated_latency_ms": round(est_latency, 1),
                "estimated_cost": round(est_cost, 4), "load_norm": round(load_norm, 3)}

    def route(self, request, queue_depth: int) -> tuple[DeploymentProfile, list[dict]]:
        """Pick a model. aegis-auto: score all candidates, restrict to SLO-feasible
        set when possible. Explicit model request: honor it or raise invalid_model."""
        from aegis.errors import InvalidModelError
        if request.model not in ("aegis-auto", "auto"):
            prof = self.registry.get(request.model)
            if prof is None:
                raise InvalidModelError("unknown model", requested=request.model,
                                        available=[p.key for p in self.registry.candidates()])
            return prof, []
        candidates = self.registry.candidates()
        scored = [self.score(p, request.prompt_tokens, request.max_tokens,
                             queue_depth, request.latency_slo_ms) for p in candidates]
        feasible = [s for s in scored if s["estimated_latency_ms"] <= request.latency_slo_ms]
        pool = feasible if feasible else scored
        best = max(pool, key=lambda s: s["score"])
        return self.registry.get(*best["model"].split(":")), sorted(scored, key=lambda s: -s["score"])
