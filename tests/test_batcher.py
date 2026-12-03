import time
from aegis.telemetry import InferenceRequest
from scheduler.scheduler import RequestScheduler
from batching.batcher import BatchController

def mkreq(max_tokens=64):
    r = InferenceRequest(model="aegis-auto",
                         messages=[{"role": "user", "content": "hi"}],
                         max_tokens=max_tokens)
    r.prompt_tokens = 10
    return r

def setup(n, **kw):
    s = RequestScheduler(policy="fifo")
    rs = [mkreq() for _ in range(n)]
    for r in rs:
        s.enqueue(r)
    return s, rs

def test_batch_forms_up_to_max_size():
    s, _ = setup(10)
    b = BatchController(s, max_batch_size=4, max_wait_ms=5, max_tokens=100000)
    batch = b.try_form_batch()
    assert len(batch) == 4

def test_token_budget_closes_batch():
    s, _ = setup(6)
    b = BatchController(s, max_batch_size=8, max_wait_ms=5, max_tokens=200)
    batch = b.try_form_batch()            # each needs 74 tokens -> fits 2
    assert len(batch) == 2
    assert s.depth() == 4                 # rejected request requeued, not dropped

def test_empty_queue_returns_none():
    s, _ = setup(0)
    b = BatchController(s, max_batch_size=4)
    assert b.try_form_batch() is None

def test_stats_tracked():
    s, _ = setup(3)
    b = BatchController(s, max_batch_size=8, max_wait_ms=2)
    b.try_form_batch()
    st = b.stats()
    assert st["batches_formed"] == 1 and st["avg_batch_size"] == 3
