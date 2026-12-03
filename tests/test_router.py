from aegis.config import load_models
from aegis.telemetry import InferenceRequest
from aegis.errors import InvalidModelError
from inference.model_registry import ModelRegistry
from router.policy import ModelRouter
import pytest

def mkrouter():
    return ModelRouter(ModelRegistry(load_models()))

def mkreq(model="aegis-auto", slo=2000, max_tokens=64, prompt="hi"):
    r = InferenceRequest(model=model, messages=[{"role": "user", "content": prompt}],
                         max_tokens=max_tokens, latency_slo_ms=slo)
    r.prompt_tokens = 8
    return r

def test_registry_has_profiles():
    reg = ModelRegistry(load_models())
    keys = [p.key for p in reg.candidates()]
    assert "mistral-7b:INT4" in keys and "llama-3.1-8b:FP16" in keys

def test_tight_slo_prefers_fast_small_model():
    # SLO=800ms: 8B FP16 is SLO-infeasible at these token counts, so the router
    # must restrict to the feasible set and pick a small quantized model.
    r = mkrouter()
    prof, scored = r.route(mkreq(slo=800, max_tokens=32), queue_depth=0)
    assert prof.parameter_size_b <= 3.5
    assert scored and all("score" in s for s in scored)

def test_relaxed_slo_can_pick_quality_model():
    r = mkrouter()
    prof, _ = r.route(mkreq(slo=60000, max_tokens=16), queue_depth=0)
    assert prof.quality_score >= 0.9

def test_invalid_model_raises():
    with pytest.raises(InvalidModelError):
        mkrouter().route(mkreq(model="gpt-9000"), 0)

def test_explicit_model_honored():
    prof, _ = mkrouter().route(mkreq(model="mistral-7b"), 0)
    assert prof.model_id == "mistral-7b"

def test_tpot_degrades_with_batch_size():
    reg = ModelRegistry(load_models())
    p = reg.get("mistral-7b", "INT4")
    assert p.tpot_ms(8) > p.tpot_ms(1)
    # but aggregate throughput still improves with batch
    assert 8 / p.tpot_ms(8) > 1 / p.tpot_ms(1)
