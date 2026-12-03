import time
from aegis.workers.manager import WorkerManager, WorkerState

def mk(wid="w1"):
    return WorkerState(worker_id=wid, gpu_type="T4 (sim)", vram_total_gb=16,
                       supports=["m:INT4"])

def test_register_heartbeat_deregister_recover():
    wm = WorkerManager(heartbeat_timeout_s=0.05)
    wm.register(mk())
    assert wm.healthy()[0].worker_id == "w1"
    time.sleep(0.08)
    timed_out = wm.check_health()
    assert timed_out == ["w1"]
    assert wm.healthy() == []             # removed from routing pool
    wm.register(mk())                     # worker restarts and re-registers
    assert wm.healthy()[0].status == "HEALTHY"
    assert wm.deregistrations == 1

def test_model_support_filtering():
    wm = WorkerManager()
    wm.register(mk("w1"))
    wm.register(WorkerState(worker_id="w2", gpu_type="A100 (sim)",
                            vram_total_gb=80, supports=["m:FP16"]))
    assert [w.worker_id for w in wm.healthy("m:FP16")] == ["w2"]
    assert len(wm.healthy("m:INT4")) == 1
