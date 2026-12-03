import pytest
from aegis.cache.kv_cache import KVCacheManager
from aegis.errors import GPUOOMError

def test_alloc_release_accounting():
    kv = KVCacheManager(num_blocks=8, block_size_tokens=16)
    bids = kv.allocate("r1", 20)          # 2 blocks
    assert len(bids) == 2
    snap = kv.snapshot()
    assert snap["used_blocks"] == 2 and snap["free_blocks"] == 6
    assert kv.release("r1") == 2
    assert kv.snapshot()["free_blocks"] == 8

def test_lru_eviction_under_pressure():
    kv = KVCacheManager(num_blocks=4, block_size_tokens=16)
    kv.allocate("r1", 16); kv.allocate("r2", 16); kv.allocate("r3", 16)
    kv.allocate("r4", 32)                 # forces eviction of r1 (LRU)
    s = kv.snapshot()
    assert s["evictions"] >= 1 and s["oom_events"] == 0

def test_oom_when_nothing_evictable_possible():
    kv = KVCacheManager(num_blocks=2, block_size_tokens=16)
    with pytest.raises(GPUOOMError):
        kv.allocate("big", 10 * 16)       # needs 10 blocks, only 2 exist
    assert kv.snapshot()["oom_events"] == 1

def test_fragmentation_metric():
    kv = KVCacheManager(num_blocks=4, block_size_tokens=16)
    kv.allocate("r1", 8)                  # half of one block used
    assert 0.0 < kv.internal_fragmentation() <= 1.0
