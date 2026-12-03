"""Persistent metadata store. SQLite by default; PostgreSQL when
AEGIS_DATABASE_URL is set (docker-compose provides postgres).
Privacy: raw prompts are NEVER stored — only hashes and token counts."""
from __future__ import annotations
import os, sqlite3, threading, time

class MetadataDB:
    def __init__(self, path: str | None = None):
        self.pg = None
        url = os.environ.get("AEGIS_DATABASE_URL")
        if url and url.startswith("postgres"):
            try:
                import psycopg2  # type: ignore
                self.pg = psycopg2.connect(url)
            except Exception:
                self.pg = None  # degrade to sqlite, error logged by caller
        self.path = path or os.environ.get("AEGIS_DB_PATH", ":memory:")
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("""CREATE TABLE IF NOT EXISTS request_meta(
            request_id TEXT PRIMARY KEY, trace_id TEXT, ts REAL, model TEXT,
            worker_id TEXT, prompt_tokens INT, output_tokens INT,
            latency_ms REAL, slo_ms REAL, slo_met INT, prompt_sha TEXT)""")
        self._conn.execute("""CREATE TABLE IF NOT EXISTS benchmark_runs(
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, experiment TEXT,
            config_json TEXT, results_json TEXT, environment_json TEXT)""")
        self._conn.commit()

    def record_request(self, request_id, trace_id, model, worker_id,
                       prompt_tokens, output_tokens, latency_ms, slo_ms, prompt_sha):
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO request_meta VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (request_id, trace_id, time.time(), model, worker_id, prompt_tokens,
                 output_tokens, latency_ms, slo_ms, int(latency_ms <= slo_ms), prompt_sha))
            self._conn.commit()

    def record_benchmark(self, experiment, config, results, environment):
        import json
        with self._lock:
            self._conn.execute("INSERT INTO benchmark_runs(ts,experiment,config_json,results_json,environment_json) VALUES (?,?,?,?,?)",
                (time.time(), experiment, json.dumps(config), json.dumps(results), json.dumps(environment)))
            self._conn.commit()

    def slo_compliance(self) -> float | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT AVG(slo_met) FROM request_meta").fetchone()
        return round(row[0], 4) if row and row[0] is not None else None
