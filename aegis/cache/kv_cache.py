"""Block-pool KV-cache manager with LRU eviction (simplified, educational).

Production note: PagedAttention (vLLM) pages KV at block granularity with
reference counting and prefix sharing; this pool models allocation, eviction,
and accounting but blocks are NOT shared between sequences.
"""
from __future__ import annotations
import threading, time
from collections import OrderedDict
from dataclasses import dataclass, field
from aegis.errors import GPUOOMError

@dataclass
class Block:
    block_id: int
    owner: str | None = None
    tokens: int = 0
    last_used: float = field(default_factory=time.monotonic)

class KVCacheManager:
    def __init__(self, num_blocks: int, block_size_tokens: int = 16, metrics=None):
        self.block_size = block_size_tokens
        self.blocks = [Block(i) for i in range(num_blocks)]
        self._free = [b.block_id for b in self.blocks]
        self._lru: "OrderedDict[int, None]" = OrderedDict()
        self._lock = threading.RLock()  # re-entrant: snapshot() calls internal_fragmentation()
        self.metrics = metrics
        self.stats = {"hits": 0, "misses": 0, "evictions": 0,
                      "allocations": 0, "releases": 0, "oom_events": 0}

    def allocate(self, owner: str, tokens: int) -> list[int]:
        needed = max(1, -(-tokens // self.block_size))
        evicted = 0
        with self._lock:
            while len(self._free) < needed and self._lru:
                bid, _ = self._lru.popitem(last=False)  # evict LRU
                blk = self.blocks[bid]
                blk.owner, blk.tokens = None, 0
                self._free.append(bid)
                evicted += 1
            if len(self._free) < needed:
                self.stats["oom_events"] += 1
                self.stats["evictions"] += evicted
                raise GPUOOMError("KV cache exhausted", needed_blocks=needed,
                                  free_blocks=len(self._free))
            out = []
            remaining = tokens
            for _ in range(needed):
                bid = self._free.pop()
                blk = self.blocks[bid]
                blk.owner = owner
                blk.tokens = min(self.block_size, remaining)
                remaining -= blk.tokens
                blk.last_used = time.monotonic()
                self._lru[bid] = None
                out.append(bid)
            self.stats["allocations"] += needed
            self.stats["evictions"] += evicted
        if self.metrics:
            self.metrics.gauge("kv_cache_utilization", self.utilization())
        return out

    def touch(self, block_ids: list[int]) -> None:
        with self._lock:
            for bid in block_ids:
                if bid in self._lru:
                    self._lru.move_to_end(bid)
                    self.blocks[bid].last_used = time.monotonic()
                    self.stats["hits"] += 1

    def release(self, owner: str) -> int:
        freed = 0
        with self._lock:
            for blk in self.blocks:
                if blk.owner == owner:
                    blk.owner, blk.tokens = None, 0
                    self._free.append(blk.block_id)
                    self._lru.pop(blk.block_id, None)
                    freed += 1
            self.stats["releases"] += freed
        return freed

    def utilization(self) -> float:
        total = len(self.blocks)
        return (total - len(self._free)) / total if total else 0.0

    def internal_fragmentation(self) -> float:
        """Fraction of allocated token-capacity that is unused (fixed-size blocks)."""
        with self._lock:
            alloc = [b for b in self.blocks if b.owner is not None]
            if not alloc:
                return 0.0
            cap = len(alloc) * self.block_size
            used = sum(b.tokens for b in alloc)
            return 1.0 - used / cap if cap else 0.0

    def snapshot(self) -> dict:
        with self._lock:
            return {"total_blocks": len(self.blocks), "free_blocks": len(self._free),
                    "used_blocks": len(self.blocks) - len(self._free),
                    "block_size_tokens": self.block_size,
                    "utilization": round(self.utilization(), 4),
                    "internal_fragmentation": round(self.internal_fragmentation(), 4),
                    **self.stats}
