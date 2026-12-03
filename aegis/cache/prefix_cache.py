"""Prefix cache: content-addressed reuse of computed prompt-prefix state."""
from __future__ import annotations
import hashlib, threading, time
from collections import OrderedDict

class PrefixCache:
    def __init__(self, max_entries: int = 256, metrics=None):
        self.max_entries = max_entries
        self._store: "OrderedDict[str, dict]" = OrderedDict()
        self._lock = threading.Lock()
        self.metrics = metrics
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.tokens_saved = 0

    @staticmethod
    def key(model: str, prefix_text: str) -> str:
        return hashlib.sha256(f"{model}::{prefix_text}".encode()).hexdigest()

    def lookup(self, model: str, prefix_text: str, prefix_tokens: int) -> tuple[str, bool]:
        k = self.key(model, prefix_text)
        with self._lock:
            if k in self._store:
                self._store.move_to_end(k)
                self.hits += 1
                self.tokens_saved += prefix_tokens
                if self.metrics:
                    self.metrics.inc("prefix_cache_hits")
                    self.metrics.inc("prefix_tokens_saved", prefix_tokens)
                return k, True
            self.misses += 1
            if self.metrics:
                self.metrics.inc("prefix_cache_misses")
            return k, False

    def store(self, key: str, model: str, prefix_tokens: int) -> None:
        with self._lock:
            self._store[key] = {"model": model, "tokens": prefix_tokens,
                                "ts": time.monotonic()}
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
                self.evictions += 1

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def snapshot(self) -> dict:
        with self._lock:
            return {"entries": len(self._store), "max_entries": self.max_entries,
                    "hits": self.hits, "misses": self.misses,
                    "hit_rate": round(self.hit_rate, 4),
                    "tokens_saved": self.tokens_saved, "evictions": self.evictions}
