import pytest
from aegis.errors import RateLimitedError
from gateway.middleware.ratelimit import TokenBucket, RateLimiter

def test_token_bucket_blocks_burst():
    b = TokenBucket(rate_per_s=1.0, capacity=2.0)
    assert b.allow() and b.allow()
    assert not b.allow()

def test_concurrency_limit():
    rl = RateLimiter(requests_per_s=1000, tokens_per_s=10**9, max_concurrent=2)
    rl.acquire(); rl.acquire()
    with pytest.raises(RateLimitedError):
        rl.acquire()
    rl.release()
    rl.acquire()

def test_rps_limit_raises():
    rl = RateLimiter(requests_per_s=1.0, tokens_per_s=10**9, max_concurrent=100)
    rl.acquire(); rl.acquire()            # capacity = 2*rps
    with pytest.raises(RateLimitedError):
        rl.acquire()
