import time
import pytest
from aegis.telemetry import InferenceRequest
from aegis.errors import QueueOverloadError
from scheduler.scheduler import RequestScheduler

def mkreq(priority=0, slo_ms=2000):
    return InferenceRequest(model="aegis-auto",
                            messages=[{"role": "user", "content": "hello"}],
                            priority=priority, latency_slo_ms=slo_ms)

def test_fifo_order():
    s = RequestScheduler(policy="fifo")
    rs = [mkreq() for _ in range(5)]
    for r in rs:
        s.enqueue(r)
    out = [s.dequeue(0.01) for _ in range(5)]
    assert out == rs

def test_priority_beats_earlier_arrival():
    s = RequestScheduler(policy="priority")
    low, high = mkreq(0), mkreq(5)
    s.enqueue(low); s.enqueue(high)
    assert s.dequeue(0.01) is high

def test_aging_prevents_starvation():
    s = RequestScheduler(policy="slo", aging_factor=1000.0, slo_urgency_weight=0.0)
    old = mkreq(0)
    s.enqueue(old)
    time.sleep(0.05)  # old request ages
    for _ in range(20):
        s.enqueue(mkreq(priority=9))  # flood of high-priority arrivals
    assert s.dequeue(0.01) is old

def test_slo_urgency_promotes_deadline_critical():
    s = RequestScheduler(policy="slo", aging_factor=0.0, slo_urgency_weight=10.0)
    urgent = mkreq(priority=0, slo_ms=50)
    normal = mkreq(priority=3, slo_ms=60000)
    s.enqueue(urgent)
    time.sleep(0.05)  # urgent request approaches its 50ms deadline
    s.enqueue(normal)
    assert s.dequeue(0.01) is urgent

def test_admission_control_rejects_at_max_depth():
    s = RequestScheduler(policy="fifo", max_depth=3)
    for _ in range(3):
        s.enqueue(mkreq())
    with pytest.raises(QueueOverloadError):
        s.enqueue(mkreq())
    assert s.depth() == 3

def test_dequeue_empty_returns_none():
    s = RequestScheduler(policy="fifo")
    assert s.dequeue(0.01) is None
