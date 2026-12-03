import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["AEGIS_API_KEY"] = "test-key"
from fastapi.testclient import TestClient
from aegis.config import load_config
from gateway.app import build_app

cfg = load_config()
cfg["time_scale"] = 0.1
cfg["security"]["api_key"] = "test-key"
t0 = time.time()
with TestClient(build_app(cfg)) as c:
    print("startup_ok", round(time.time() - t0, 2))
    t0 = time.time()
    r = c.post("/v1/chat/completions",
               json={"model": "aegis-auto",
                     "messages": [{"role": "user", "content": "Explain TCP congestion control"}],
                     "max_tokens": 16, "latency_slo_ms": 20000},
               headers={"X-API-Key": "test-key"})
    print("status", r.status_code, "dt_s", round(time.time() - t0, 2))
    print(r.text[:600])
