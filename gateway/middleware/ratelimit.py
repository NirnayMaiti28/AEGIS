"""Token-bucket rate limiter (requests/sec, tokens/sec, concurrent requests)."""
from __future__ import annotations
import threading, time
from aegis.errors import RateLimitedError

class TokenBucket:
    def __init__(self, rate_per_s: float, capacity: float):
        self.rate = rate_per_s
        self.capacity = capacity
        self.tokens = capacity
        self.updated = time.monotonic()
        self._lock = threading.Lock()

    def allow(self, n: float = 1.0) -> bool:
        with self._lock:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens >= n:
                self.tokens -= n
                return True
            return False

class RateLimiter:
    def __init__(self, requests_per_s: float = 50.0, tokens_per_s: float = 100000.0,
                 max_concurrent: int = 128, metrics=None):
        self.req_bucket = TokenBucket(requests_per_s, requests_per_s * 2)
        self.tok_bucket = TokenBucket(tokens_per_s, tokens_per_s * 2)
        self.max_concurrent = max_concurrent
        self.in_flight = 0
        self._lock = threading.Lock()
        self.metrics = metrics

    def acquire(self, est_tokens: int = 0) -> None:
        if not self.req_bucket.allow(1.0):
            if self.metrics: self.metrics.inc("rate_limited", kind="rps")
            raise RateLimitedError("requests/sec limit exceeded")
        if est_tokens and not self.tok_bucket.allow(est_tokens):
            if self.metrics: self.metrics.inc("rate_limited", kind="tps")
            raise RateLimitedError("tokens/sec limit exceeded")
        with self._lock:
            if self.in_flight >= self.max_concurrent:
                if self.metrics: self.metrics.inc("rate_limited", kind="concurrency")
                raise RateLimitedError("concurrent request limit exceeded")
            self.in_flight += 1
            if self.metrics: self.metrics.gauge("requests_in_flight", self.in_flight)

    def release(self) -> None:
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)
            if self.metrics: self.metrics.gauge("requests_in_flight", self.in_flight)
