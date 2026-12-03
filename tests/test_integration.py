import os
os.environ["AEGIS_API_KEY"] = "test-key"
os.environ["AEGIS_TIME_SCALE"] = "0.1"
import pytest
from fastapi.testclient import TestClient
from aegis.config import load_config
from gateway.app import build_app

@pytest.fixture(scope="module")
def client():
    cfg = load_config()
    cfg["time_scale"] = 0.1
    cfg["rate_limit"]["requests_per_s"] = 10000
    cfg["security"]["api_key"] = "test-key"
    with TestClient(build_app(cfg)) as c:
        yield c

H = {"X-API-Key": "test-key"}
PAYLOAD = {"model": "aegis-auto",
           "messages": [{"role": "user", "content": "Explain TCP congestion control"}],
           "max_tokens": 32, "latency_slo_ms": 30000}

def test_health_ready_models(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/ready").json()["ready"] is True
    models = client.get("/v1/models").json()["data"]
    assert any(m["id"] == "mistral-7b:INT4" for m in models)

def test_chat_completion_lifecycle(client):
    r = client.post("/v1/chat/completions", json=PAYLOAD, headers=H)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "chat.completion"
    meta = body["aegis"]
    assert meta["worker_id"].startswith("gpu-")
    rid = meta["request_id"]
    stages = [e["stage"] for e in client.get(f"/api/requests/{rid}/lifecycle").json()["stages"]]
    for s in ["RECEIVED", "VALIDATED", "CLASSIFIED", "CACHE_CHECK", "MODEL_SELECTED",
              "QUEUED", "BATCHED", "PREFILL", "DECODE", "POSTPROCESS", "COMPLETED"]:
        assert s in stages, f"missing stage {s}"

def test_auth_required(client):
    assert client.post("/v1/chat/completions", json=PAYLOAD).status_code == 401

def test_response_cache_hit(client):
    r1 = client.post("/v1/chat/completions", json=PAYLOAD, headers=H)
    r2 = client.post("/v1/chat/completions", json=PAYLOAD, headers=H)
    assert r2.json()["aegis"]["cached"] is True
    # Cache hit skips inference entirely; latency should be sub-millisecond.
    # We allow generous headroom (50ms) because wall-clock jitter in CI can
    # make sub-ms measurements unreliable — the important assertion is cached=True.
    assert r2.json()["aegis"]["latency_ms"] < 50.0

def test_invalid_model_400(client):
    bad = dict(PAYLOAD, model="does-not-exist")
    r = client.post("/v1/chat/completions", json=bad, headers=H)
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_model"

def test_malformed_request_422(client):
    r = client.post("/v1/chat/completions", json={"model": "aegis-auto"}, headers=H)
    assert r.status_code == 422

def test_worker_failure_and_recovery(client):
    assert client.post("/admin/workers/gpu-01/kill", headers=H).json()["killed"] is True
    ws = {w["worker_id"]: w["status"] for w in client.get("/workers").json()["workers"]}
    assert ws["gpu-01"] == "DOWN"
    # requests still complete: rerouted to remaining healthy workers
    p2 = dict(PAYLOAD, messages=[{"role": "user", "content": "post-failure request"}])
    assert client.post("/v1/chat/completions", json=p2, headers=H).status_code == 200
    assert client.post("/admin/workers/gpu-01/recover", headers=H).json()["status"] == "HEALTHY"

def test_metrics_endpoint_prometheus_format(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "requests_total" in r.text
