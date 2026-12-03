from aegis.cache.response_cache import ResponseCache
from aegis.cache.prefix_cache import PrefixCache

def test_response_cache_hit_miss_and_key_stability():
    c = ResponseCache(max_entries=4)
    k1 = ResponseCache.make_key("m", [{"role": "user", "content": "hi"}], 0.7, 64)
    k2 = ResponseCache.make_key("m", [{"role": "user", "content": "hi"}], 0.7, 64)
    k3 = ResponseCache.make_key("m", [{"role": "user", "content": "hi"}], 0.8, 64)
    assert k1 == k2 and k1 != k3          # temperature changes the key
    assert c.get(k1) is None
    c.put(k1, {"v": 1})
    assert c.get(k1) == {"v": 1}
    assert c.hits == 1 and c.misses == 1 and c.hit_rate == 0.5

def test_response_cache_lru_eviction():
    c = ResponseCache(max_entries=2)
    for i in range(3):
        c.put(f"k{i}", {"i": i})
    assert c.get("k0") is None            # evicted
    assert c.evictions == 1

def test_prefix_cache_reuse_and_token_savings():
    p = PrefixCache(max_entries=4)
    key, hit = p.lookup("m:INT4", "system prompt policy", 12)
    assert not hit
    p.store(key, "m:INT4", 12)
    key2, hit2 = p.lookup("m:INT4", "system prompt policy", 12)
    assert hit2 and p.tokens_saved == 12
    key3, hit3 = p.lookup("m:INT4", "different prefix", 5)
    assert not hit3
    assert round(p.hit_rate, 3) == round(1 / 3, 3)
