"""Continuous batching controller: forms batches under size/token/time budgets."""
from __future__ import annotations
import asyncio, time

class BatchController:
    def __init__(self, scheduler, max_batch_size: int = 8, max_wait_ms: float = 20.0,
                 max_tokens: int = 4096, metrics=None, telemetry=None, time_scale: float = 1.0):
        self.scheduler = scheduler
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_ms / 1000.0
        self.max_tokens = max_tokens
        self.metrics = metrics
        self.telemetry = telemetry
        self.time_scale = time_scale
        self.batches_formed = 0
        self.batch_sizes: list[int] = []

    def try_form_batch(self) -> list | None:
        first = self.scheduler.dequeue(timeout_s=0.02)
        if first is None:
            return None
        batch = [first]
        token_budget = first.prompt_tokens + first.max_tokens
        deadline = time.monotonic() + self.max_wait_s * self.time_scale
        while len(batch) < self.max_batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            nxt = self.scheduler.dequeue(timeout_s=min(remaining, 0.02))
            if nxt is None:
                break
            need = nxt.prompt_tokens + nxt.max_tokens
            if token_budget + need > self.max_tokens:
                self.scheduler.enqueue(nxt)  # token budget: requeue, batch closes
                break
            batch.append(nxt)
            token_budget += need
        self.batches_formed += 1
        self.batch_sizes.append(len(batch))
        if self.metrics:
            self.metrics.observe("batch_size", len(batch))
            self.metrics.inc("batches_formed")
        if self.telemetry:
            for r in batch:
                self.telemetry.emit(r, "BATCHED", batch_size=len(batch),
                                    token_budget=token_budget)
        return batch

    def stats(self) -> dict:
        sizes = self.batch_sizes
        return {"batches_formed": self.batches_formed,
                "avg_batch_size": round(sum(sizes) / len(sizes), 2) if sizes else 0.0,
                "max_batch_size_seen": max(sizes) if sizes else 0,
                "max_batch_size_config": self.max_batch_size,
                "max_wait_ms_config": self.max_wait_s * 1000}
