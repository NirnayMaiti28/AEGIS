"""Metrics registry: in-process counters/gauges/histograms + optional Prometheus export."""
from __future__ import annotations
import threading
from collections import defaultdict

try:
    from prometheus_client import (Counter, Gauge, Histogram, CollectorRegistry,
                                   generate_latest, CONTENT_TYPE_LATEST)
    _PROM = True
except ImportError:  # pragma: no cover
    _PROM = False

class Metrics:
    def __init__(self, use_prometheus: bool = True):
        self._lock = threading.Lock()
        self._counters: dict[str, float] = defaultdict(float)
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, list[float]] = defaultdict(list)
        self._prom_on = use_prometheus and _PROM
        if self._prom_on:
            self.registry = CollectorRegistry()
            self._pc, self._pg, self._ph = {}, {}, {}

    @staticmethod
    def _key(name: str, labels: dict | None) -> str:
        if not labels:
            return name
        return name + "|" + ",".join(f"{k}={v}" for k, v in sorted(labels.items()))

    def inc(self, name: str, value: float = 1.0, **labels) -> None:
        with self._lock:
            self._counters[self._key(name, labels)] += value
        if self._prom_on:
            lk = tuple(sorted(labels))
            if (name, lk) not in self._pc:
                # prometheus_client appends '_total' to Counter samples;
                # strip our own suffix to avoid 'requests_total_total'.
                pname = name[:-6] if name.endswith("_total") else name
                self._pc[(name, lk)] = Counter(pname.replace(".", "_"), name,
                                               list(labels), registry=self.registry)
            c = self._pc[(name, lk)]
            (c.labels(**labels) if labels else c).inc(value)

    def gauge(self, name: str, value: float, **labels) -> None:
        with self._lock:
            self._gauges[self._key(name, labels)] = value
        if self._prom_on:
            lk = tuple(sorted(labels))
            if (name, lk) not in self._pg:
                self._pg[(name, lk)] = Gauge(name.replace(".", "_"), name,
                                             list(labels), registry=self.registry)
            g = self._pg[(name, lk)]
            (g.labels(**labels) if labels else g).set(value)

    def observe(self, name: str, value: float, **labels) -> None:
        with self._lock:
            h = self._histograms[self._key(name, labels)]
            h.append(value)
            if len(h) > 50000:
                del h[:10000]
        if self._prom_on:
            lk = tuple(sorted(labels))
            if (name, lk) not in self._ph:
                self._ph[(name, lk)] = Histogram(name.replace(".", "_"), name,
                                                 list(labels), registry=self.registry)
            hh = self._ph[(name, lk)]
            (hh.labels(**labels) if labels else hh).observe(value)

    def percentile(self, name: str, q: float, **labels) -> float | None:
        with self._lock:
            data = sorted(self._histograms.get(self._key(name, labels), []))
        if not data:
            return None
        idx = min(len(data) - 1, max(0, int(q / 100.0 * len(data))))
        return data[idx]

    def snapshot(self) -> dict:
        with self._lock:
            hists = {}
            for k, v in self._histograms.items():
                s = sorted(v)
                if s:
                    hists[k] = {"count": len(s), "min": s[0], "max": s[-1],
                                "mean": sum(s) / len(s),
                                "p50": s[int(0.50 * (len(s) - 1))],
                                "p95": s[int(0.95 * (len(s) - 1))],
                                "p99": s[int(0.99 * (len(s) - 1))]}
            return {"counters": dict(self._counters), "gauges": dict(self._gauges),
                    "histograms": hists}

    def prometheus(self) -> tuple[bytes, str] | None:
        if not self._prom_on:
            return None
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
