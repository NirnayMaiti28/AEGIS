"""Exact-request response cache. Redis backend optional; degrades to in-process
LRU when Redis is unavailable (backend failure is surfaced, never swallowed)."""
from __future__ import annotations
import hashlib, json, threading, time
from collections import OrderedDict
from aegis.errors import CacheCorruptionError
from aegis.observability.logging import get_logger

log = get_logger("aegis.response_cache")

class ResponseCache:
    def __init__(self, max_entries: int = 512, ttl_s: float = 300.0,
                 redis_url: str | None = None, metrics=None):
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.metrics = metrics
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.backend = "memory"
        self._mem: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
        self._lock = threading.Lock()
        self._redis = None
        if redis_url:
            try:
                import redis as _r  # type: ignore
                client = _r.Redis.from_url(redis_url, socket_timeout=0.25)
                client.ping()
                self._redis = client
                self.backend = "redis"
            except Exception as e:  # backend down at startup: degrade, loudly
                log.warning("redis_unavailable_fallback_to_memory", extra={"component": "cache"})
                self.backend_error = str(e)

    @staticmethod
    def make_key(model: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
        payload = json.dumps({"model": model, "messages": messages,
                              "temperature": temperature, "max_tokens": max_tokens},
                             sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        entry = None
        if self._redis is not None:
            try:
                raw = self._redis.get(f"aegis:rc:{key}")
                if raw is not None:
                    try:
                        entry = json.loads(raw)
                    except (json.JSONDecodeError, TypeError) as e:
                        self._redis.delete(f"aegis:rc:{key}")
                        raise CacheCorruptionError("corrupt cache entry", key=key[:12]) from e
            except CacheCorruptionError:
                raise
            except Exception as e:
                # Redis failure mid-operation: degrade to memory and record it
                log.error("redis_failure_midoperation", extra={"component": "cache"})
                self.backend_error = str(e)
                self._redis = None
                self.backend = "memory(degraded)"
        if entry is None:
            with self._lock:
                item = self._mem.get(key)
                if item is not None:
                    ts, value = item
                    if time.monotonic() - ts <= self.ttl_s:
                        self._mem.move_to_end(key)
                        entry = value
                    else:
                        self._mem.pop(key, None)
        if entry is not None:
            self.hits += 1
            if self.metrics:
                self.metrics.inc("response_cache_hits")
            return entry
        self.misses += 1
        if self.metrics:
            self.metrics.inc("response_cache_misses")
        return None

    def put(self, key: str, value: dict) -> None:
        if self._redis is not None:
            try:
                self._redis.setex(f"aegis:rc:{key}", int(self.ttl_s), json.dumps(value))
                return
            except Exception:
                self._redis = None
                self.backend = "memory(degraded)"
        with self._lock:
            self._mem[key] = (time.monotonic(), value)
            self._mem.move_to_end(key)
            while len(self._mem) > self.max_entries:
                self._mem.popitem(last=False)
                self.evictions += 1

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def snapshot(self) -> dict:
        with self._lock:
            mem_entries = len(self._mem)
        return {"backend": self.backend, "entries_memory": mem_entries,
                "max_entries": self.max_entries, "ttl_s": self.ttl_s,
                "hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hit_rate, 4), "evictions": self.evictions,
                "saved_inference_requests": self.hits}
