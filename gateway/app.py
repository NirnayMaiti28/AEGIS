"""AEGIS gateway application: OpenAI-compatible API + full inference runtime.

In-process default topology (docker-compose runs this as the 'gateway' service):
API Gateway -> Router -> Response/Prefix Cache -> Scheduler -> Batch Controller
-> GPU Workers (logical) -> KV Manager. Components are modules here; the repo
documents the service-split path (gRPC/NATS) for multi-process deployment.
"""
from __future__ import annotations
import asyncio, hashlib, os, sys, time
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, Request, Depends
from fastapi.responses import JSONResponse, FileResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware

from aegis.config import load_config, load_models
from aegis.errors import (AegisError, InvalidModelError, QueueOverloadError,
                          RequestTimeoutError, WorkerUnavailableError, GPUOOMError)
from aegis.telemetry import InferenceRequest, TelemetrySink, estimate_tokens
from aegis.observability.metrics import Metrics
from aegis.observability.logging import get_logger, audit_logger
from aegis.observability.tracing import span
from aegis.cache.response_cache import ResponseCache
from aegis.cache.prefix_cache import PrefixCache
from aegis.cache.kv_cache import KVCacheManager
from aegis.workers.manager import WorkerManager, WorkerState
from aegis.db import MetadataDB
from inference.model_registry import ModelRegistry
from inference.engine import InferenceEngine
from router.policy import ModelRouter
from scheduler.scheduler import RequestScheduler
from batching.batcher import BatchController
from gateway.schemas import ChatCompletionRequest
from gateway.middleware.ratelimit import RateLimiter

log = get_logger("aegis.gateway")
audit = audit_logger()
FRONTEND = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")


class AegisRuntime:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.mode = cfg.get("execution_mode", "simulation")
        self.time_scale = float(cfg.get("time_scale", 1.0))
        self.metrics = Metrics()
        self.telemetry = TelemetrySink()
        self.db = MetadataDB()
        self.registry = ModelRegistry(load_models(), mode=self.mode)
        self.engine = InferenceEngine(self.mode, seed=cfg.get("seed", 42),
                                      time_scale=self.time_scale)
        self.router = ModelRouter(self.registry, cfg.get("router", {}).get("weights"))
        q = cfg.get("queue", {})
        s = cfg.get("scheduler", {})
        self.scheduler = RequestScheduler(
            policy=s.get("policy", "slo"), max_depth=q.get("max_depth", 100),
            rejection_policy=q.get("rejection_policy", "load_shed"),
            aging_factor=s.get("aging_factor", 0.5),
            slo_urgency_weight=s.get("slo_urgency_weight", 2.0),
            metrics=self.metrics)
        b = cfg.get("batching", {})
        self.batcher = BatchController(self.scheduler, b.get("max_batch_size", 8),
                                       b.get("max_wait_ms", 20), b.get("max_tokens", 4096),
                                       self.metrics, self.telemetry, self.time_scale)
        c = cfg.get("caches", {})
        self.response_cache = ResponseCache(**{k: v for k, v in c.get("response", {}).items()},
                                            metrics=self.metrics)
        self.prefix_cache = PrefixCache(**c.get("prefix", {}), metrics=self.metrics)
        self.kv = KVCacheManager(**c.get("kv", {"num_blocks": 512}), metrics=self.metrics)
        hb = cfg.get("timeouts", {}).get("heartbeat_timeout_s", 15)
        self.workers = WorkerManager(hb, metrics=self.metrics, logger=get_logger("aegis.workers"))
        rl = cfg.get("rate_limit", {})
        self.ratelimit = RateLimiter(rl.get("requests_per_s", 200),
                                     rl.get("tokens_per_s", 200000),
                                     rl.get("max_concurrent", 128), self.metrics)
        self.request_timeout_ms = cfg.get("timeouts", {}).get("request_timeout_ms", 15000)
        self.worker_active: dict[str, int] = {}
        self.worker_batch_cap = int(cfg.get("worker_batch_cap", 2))
        self.routing_decisions: deque = deque(maxlen=100)
        self.started_at = time.time()
        self._running = False
        self._tasks: list[asyncio.Task] = []

    # ---------------- lifecycle ----------------
    async def start(self):
        for wcfg in self.cfg.get("workers", []):
            self.workers.register(WorkerState(**wcfg))
            self.worker_active[wcfg["worker_id"]] = 0
        self.workers.start_monitor(interval_s=1.0)
        self._running = True
        self._tasks.append(asyncio.create_task(self._dispatch_loop()))
        self._tasks.append(asyncio.create_task(self._heartbeat_loop()))
        log.info("aegis_runtime_started", extra={"component": "gateway"})

    async def stop(self):
        self._running = False
        self.workers.stop_monitor()
        for t in self._tasks:
            t.cancel()

    async def _heartbeat_loop(self):
        while self._running:
            for wid, active in list(self.worker_active.items()):
                w = self.workers.workers.get(wid)
                if w and w.status == "HEALTHY":
                    util = min(1.0, 0.15 + 0.85 * min(1.0, active / 2.0)) if active else 0.05
                    self.workers.heartbeat(wid, util, self.scheduler.depth(), active,
                                           w.model_loaded, w.precision)
                    self.metrics.gauge("gpu_utilization", util, worker=wid)
                    self.metrics.gauge("gpu_memory_used_gb",
                                       round(w.vram_total_gb * (0.3 + 0.5 * util), 2), worker=wid)
            await asyncio.sleep(1.0)

    # ---------------- dispatch & execution ----------------
    async def _dispatch_loop(self):
        while self._running:
            try:
                batch = self.batcher.try_form_batch()
            except Exception:
                log.exception("batch_formation_error", extra={"component": "batcher"})
                await asyncio.sleep(0.01)
                continue
            if not batch:
                await asyncio.sleep(0.002)
                continue
            groups: dict[str, list] = {}
            for r in batch:
                groups.setdefault(r.selected_model, []).append(r)
            for key, reqs in groups.items():
                asyncio.create_task(self._execute_group(key, reqs))

    def _pick_worker(self, model_key: str):
        """Least-loaded healthy worker with a free execution slot.
        Returns None when capacity is busy (caller requeues: backpressure via queue)."""
        healthy = [w for w in self.workers.healthy(model_key)
                   if self.worker_active.get(w.worker_id, 0) < self.worker_batch_cap]
        if not healthy:
            return None
        return min(healthy, key=lambda w: self.worker_active.get(w.worker_id, 0))

    async def _execute_group(self, model_key: str, reqs: list):
        worker = self._pick_worker(model_key)
        if worker is None:
            pool = self.workers.healthy(model_key)
            for r in reqs:
                if r.future is None or r.future.done():
                    continue
                if pool:
                    # capacity busy, not a failure: requeue (backpressure via queue depth)
                    self.scheduler.enqueue(r)
                    self.metrics.inc("requests_requeued_capacity")
                elif r.retries < 3:
                    r.retries += 1
                    self.scheduler.enqueue(r)   # re-route after worker loss
                    self.metrics.inc("requests_rerouted")
                else:
                    self._fail(r, WorkerUnavailableError(
                        "no healthy worker supports model", model=model_key))
            return
        reqs = [r for r in reqs if r.future is not None and not r.future.done()]
        if not reqs:
            return  # all requests timed out while queued; nothing to execute
        wid = worker.worker_id
        self.worker_active[wid] = self.worker_active.get(wid, 0) + 1
        profile = self.registry.get(*model_key.split(":"))
        blocks = {}
        try:
            for r in reqs:
                self.telemetry.emit(r, "WORKER_SELECTED", worker_id=wid)
                self.telemetry.emit(r, "PREFILL", model=model_key)
                tokens_needed = r.prompt_tokens + min(r.max_tokens, 96)
                try:
                    blocks[r.request_id] = self.kv.allocate(r.request_id, tokens_needed)
                except GPUOOMError as e:
                    self._fail(r, e)
            live = [r for r in reqs if r.request_id in blocks]
            if not live:
                return
            with span("inference.batch", model=model_key, batch=len(live), worker=wid):
                results = await self.engine.run_batch(profile, live)
            by_id = {res["request_id"]: res for res in results}
            for r in live:
                res = by_id[r.request_id]
                self.telemetry.emit(r, "DECODE", output_tokens=res["output_tokens"],
                                    ttft_ms=round(res["ttft_ms"], 2))
                self.telemetry.emit(r, "POSTPROCESS")
                self.metrics.inc("tokens_generated", res["output_tokens"], model=model_key)
                self.metrics.observe("ttft_ms", res["ttft_ms"], model=model_key)
                self.metrics.observe("tpot_ms", res["tpot_ms"], model=model_key)
                w = self.workers.workers.get(wid)
                if w:
                    w.tokens_served += res["output_tokens"]
                    w.model_loaded, w.precision = profile.model_id, profile.quantization
                self._complete(r, {"worker_id": wid, "profile": profile, **res})
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception("worker_execution_error", extra={"worker_id": wid, "component": "worker"})
            for r in reqs:
                if r.future is not None and not r.future.done():
                    r.retries += 1
                    if r.retries <= 3:
                        self.scheduler.enqueue(r)
                        self.metrics.inc("requests_rerouted")
                    else:
                        self._fail(r, WorkerUnavailableError("worker execution failed",
                                                             detail=str(e)))
        finally:
            for r in reqs:
                self.kv.release(r.request_id)
            self.worker_active[wid] = max(0, self.worker_active.get(wid, 1) - 1)

    def _complete(self, req: InferenceRequest, result: dict):
        if req.future is not None and not req.future.done():
            req.future.set_result(result)

    def _fail(self, req: InferenceRequest, err: AegisError):
        self.metrics.inc("requests_failed", code=err.code)
        if req.future is not None and not req.future.done():
            req.future.set_exception(err)

    # ---------------- request pipeline ----------------
    async def handle_completion(self, body: ChatCompletionRequest) -> dict:
        t0 = time.perf_counter()
        req = InferenceRequest(
            model=body.model, messages=[m.model_dump() for m in body.messages],
            temperature=body.temperature, max_tokens=body.max_tokens,
            stream=body.stream, priority=body.priority, latency_slo_ms=body.latency_slo_ms)
        if body.request_id:
            req.request_id = body.request_id
        self.metrics.inc("requests_total")
        self.telemetry.emit(req, "RECEIVED")
        self.ratelimit.acquire(estimate_tokens(req.prompt_text) + body.max_tokens)
        try:
            # VALIDATED (pydantic) + CLASSIFIED
            self.telemetry.emit(req, "VALIDATED")
            req.prompt_tokens = estimate_tokens(req.prompt_text)
            self.telemetry.emit(req, "CLASSIFIED", prompt_tokens=req.prompt_tokens,
                                max_tokens=req.max_tokens, priority=req.priority)
            # CACHE_CHECK (exact response cache)
            self.telemetry.emit(req, "CACHE_CHECK")
            ck = ResponseCache.make_key(body.model, req.messages, body.temperature, body.max_tokens)
            cached = self.response_cache.get(ck) if body.temperature == 0.0 or True else None
            if cached is not None:
                out = dict(cached)
                out["aegis"]["cached"] = True
                out["aegis"]["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                self.telemetry.emit(req, "COMPLETED", cached=True)
                self.metrics.inc("requests_completed", cached="true")
                return out
            # MODEL_SELECTED
            if ":" in body.model and body.model != "aegis-auto":
                mid, q = body.model.split(":", 1)
                prof = self.registry.get(mid, q.upper())
                if prof is None:
                    raise InvalidModelError("unknown model/precision", requested=body.model)
                scored = []
            else:
                prof, scored = self.router.route(req, self.scheduler.depth())
            req.selected_model, req.selected_precision = prof.key, prof.quantization
            self.telemetry.emit(req, "MODEL_SELECTED", model=prof.key,
                                quality=prof.quality_score)
            self.routing_decisions.appendleft({
                "ts": time.time(), "request_id": req.request_id, "selected": prof.key,
                "slo_ms": req.latency_slo_ms, "candidates": scored[:4]})
            # prefix cache
            prefix_text = "\n".join(m["content"] for m in req.messages[:-1])
            if prefix_text:
                ptoks = estimate_tokens(prefix_text)
                pk, hit = self.prefix_cache.lookup(prof.key, prefix_text, ptoks)
                req.extra["prefix_reused_tokens"] = ptoks if hit else 0
                if not hit:
                    self.prefix_cache.store(pk, prof.key, ptoks)
            # WORKER_SELECTED feasibility (actual pick happens at dispatch)
            if not self.workers.healthy(prof.key) and not any(
                    prof.key in w.supports for w in self.workers.workers.values()):
                raise WorkerUnavailableError("no worker pool supports model", model=prof.key)
            # QUEUED (admission control raises QueueOverloadError -> HTTP 429)
            self.telemetry.emit(req, "QUEUED", queue_depth=self.scheduler.depth())
            loop = asyncio.get_running_loop()
            req.future = loop.create_future()
            self.scheduler.enqueue(req)
            timeout_s = min(req.latency_slo_ms, self.request_timeout_ms) / 1000.0
            try:
                result = await asyncio.wait_for(req.future, timeout=timeout_s)
            except asyncio.TimeoutError:
                raise RequestTimeoutError("request exceeded latency budget",
                                          request_id=req.request_id, budget_ms=req.latency_slo_ms)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            slo_met = latency_ms <= req.latency_slo_ms
            if not slo_met:
                self.metrics.inc("slo_violations", stage="e2e")
            self.metrics.observe("request_duration_ms", latency_ms, model=prof.key)
            self.metrics.inc("requests_completed", cached="false")
            self.telemetry.emit(req, "COMPLETED", latency_ms=round(latency_ms, 2),
                                slo_met=slo_met)
            content = self.engine.generate_text(prof, req.prompt_text, result["output_tokens"])
            out = {
                "id": f"chatcmpl-{req.trace_id[:24]}", "object": "chat.completion",
                "created": int(time.time()), "model": prof.key,
                "choices": [{"index": 0,
                             "message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": req.prompt_tokens,
                          "completion_tokens": result["output_tokens"],
                          "total_tokens": req.prompt_tokens + result["output_tokens"]},
                "aegis": {"request_id": req.request_id, "trace_id": req.trace_id,
                          "worker_id": result["worker_id"], "cached": False,
                          "execution_mode": self.mode,
                          "prefix_reused_tokens": result["prefix_reused_tokens"],
                          "ttft_ms": round(result["ttft_ms"], 2),
                          "tpot_ms": round(result["tpot_ms"], 2),
                          "slo_ms": req.latency_slo_ms, "slo_met": slo_met,
                          "latency_ms": round(latency_ms, 2)}}
            self.response_cache.put(ck, out)
            self.db.record_request(req.request_id, req.trace_id, prof.key,
                                   result["worker_id"], req.prompt_tokens,
                                   result["output_tokens"], latency_ms,
                                   req.latency_slo_ms,
                                   hashlib.sha256(req.prompt_text.encode()).hexdigest()[:16])
            return out
        finally:
            self.ratelimit.release()


def build_app(cfg: dict | None = None) -> FastAPI:
    cfg = cfg or load_config()
    rt = AegisRuntime(cfg)
    app = FastAPI(title="AEGIS — Adaptive Execution & GPU Inference System",
                  version="0.1.0",
                  description="OpenAI-compatible inference endpoint with intelligent "
                              "routing, SLO-aware scheduling, dynamic batching, and "
                              "KV/prefix/response caching. See /docs for OpenAPI.")
    app.state.runtime = rt
    app.add_middleware(CORSMiddleware,
                       allow_origins=cfg.get("security", {}).get("cors_origins", ["*"]),
                       allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def body_limit(request: Request, call_next):
        cl = request.headers.get("content-length")
        if cl and int(cl) > 1_000_000:
            return JSONResponse({"error": {"code": "payload_too_large",
                                           "message": "request body exceeds 1MB"}}, 413)
        return await call_next(request)

    def require_key(request: Request):
        want = cfg.get("security", {}).get("api_key")
        if not want:
            return
        got = request.headers.get("x-api-key", "")
        if got != want:
            audit.warning("auth_failed", extra={"component": "gateway"})
            from fastapi import HTTPException
            raise HTTPException(401, {"error": {"code": "unauthorized",
                                                "message": "invalid or missing X-API-Key"}})

    @app.exception_handler(AegisError)
    async def aegis_errors(_: Request, exc: AegisError):
        return JSONResponse(exc.to_dict(), exc.http_status)

    @app.on_event("startup")
    async def _start():
        await rt.start()

    @app.on_event("shutdown")
    async def _stop():
        await rt.stop()

    # ---------------- core API ----------------
    @app.post("/v1/chat/completions", tags=["inference"])
    async def chat_completions(body: ChatCompletionRequest, _: None = Depends(require_key)):
        return await rt.handle_completion(body)

    @app.get("/v1/models", tags=["inference"])
    async def models():
        return {"object": "list", "data": rt.registry.list_models()}

    @app.get("/health", tags=["ops"])
    async def health():
        return {"status": "ok", "uptime_s": round(time.time() - rt.started_at, 1)}

    @app.get("/ready", tags=["ops"])
    async def ready():
        healthy = rt.workers.healthy()
        return JSONResponse({"ready": bool(healthy), "healthy_workers": len(healthy)},
                            200 if healthy else 503)

    @app.get("/workers", tags=["ops"])
    async def workers():
        return {"workers": rt.workers.snapshot()}

    @app.get("/metrics", tags=["ops"])
    async def metrics():
        prom = rt.metrics.prometheus()
        if prom:
            return PlainTextResponse(prom[0].decode(), media_type=prom[1])
        return PlainTextResponse("# prometheus_client not installed\n")

    # ---------------- dashboard API ----------------
    @app.get("/api/overview", tags=["dashboard"])
    async def api_overview():
        snap = rt.metrics.snapshot()
        c, h = snap["counters"], snap["histograms"]
        total = c.get("requests_total", 0)
        failed = sum(v for k, v in c.items() if k.startswith("requests_failed"))
        uptime = max(1e-6, time.time() - rt.started_at)
        lat = h.get("request_duration_ms", {})
        ws = rt.workers.snapshot()
        util = [w["utilization"] for w in ws if w["status"] == "HEALTHY"]
        return {
            "mode": rt.mode, "requests_total": total,
            "requests_per_s": round(total / uptime, 2),
            "requests_failed": failed,
            "error_rate": round(failed / total, 4) if total else 0.0,
            "p50_latency_ms": lat.get("p50"), "p95_latency_ms": lat.get("p95"),
            "p99_latency_ms": lat.get("p99"),
            "gpu_utilization_avg": round(sum(util) / len(util), 3) if util else 0.0,
            "cache_hit_rate": rt.response_cache.hit_rate,
            "prefix_cache_hit_rate": rt.prefix_cache.hit_rate,
            "slo_compliance": rt.db.slo_compliance(),
            "queue_depth": rt.scheduler.depth(),
            "tokens_generated": sum(v for k, v in c.items() if k.startswith("tokens_generated")),
            "healthy_workers": len(rt.workers.healthy()), "total_workers": len(ws),
            "honesty_note": "simulation mode: latencies/throughput are cost-model driven, "
                            "not physical GPU measurements" if rt.mode == "simulation" else ""}

    @app.get("/api/workers", tags=["dashboard"])
    async def api_workers():
        return {"workers": rt.workers.snapshot(),
                "deregistrations": rt.workers.deregistrations}

    @app.get("/api/scheduler", tags=["dashboard"])
    async def api_scheduler():
        return {"scheduler": rt.scheduler.snapshot(), "batching": rt.batcher.stats()}

    @app.get("/api/models", tags=["dashboard"])
    async def api_models():
        return {"models": rt.registry.list_models()}

    @app.get("/api/caches", tags=["dashboard"])
    async def api_caches():
        return {"response": rt.response_cache.snapshot(),
                "prefix": rt.prefix_cache.snapshot(), "kv": rt.kv.snapshot()}

    @app.get("/api/routing/decisions", tags=["dashboard"])
    async def api_routing():
        return {"decisions": list(rt.routing_decisions)}

    @app.get("/api/requests/{request_id}/lifecycle", tags=["dashboard"])
    async def api_lifecycle(request_id: str):
        return {"request_id": request_id, "stages": rt.telemetry.events(request_id)}

    @app.get("/api/benchmarks", tags=["dashboard"])
    async def api_benchmarks():
        import glob, json
        out = []
        for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), "benchmarks", "results", "*.json"))):
            try:
                with open(f) as fh:
                    d = json.load(fh)
                out.append({"file": os.path.basename(f), "experiment": d.get("experiment"),
                            "ts": d.get("environment", {}).get("timestamp_utc")})
            except Exception:
                continue
        return {"benchmarks": out}

    # ---------------- failure-injection demo controls ----------------
    @app.post("/admin/workers/{worker_id}/kill", tags=["admin"])
    async def kill_worker(worker_id: str, _: None = Depends(require_key)):
        ok = rt.workers.deregister(worker_id, reason="manual_kill")
        return {"worker_id": worker_id, "killed": ok}

    @app.post("/admin/workers/{worker_id}/recover", tags=["admin"])
    async def recover_worker(worker_id: str, _: None = Depends(require_key)):
        w = rt.workers.workers.get(worker_id)
        if not w:
            return JSONResponse({"error": "unknown worker"}, 404)
        w.status = "HEALTHY"
        w.last_heartbeat = time.monotonic()
        log.info("worker_recovered", extra={"worker_id": worker_id, "component": "worker_manager"})
        return {"worker_id": worker_id, "status": "HEALTHY"}

    @app.get("/", include_in_schema=False)
    @app.get("/dashboard", include_in_schema=False)
    async def dashboard():
        return FileResponse(os.path.join(FRONTEND, "index.html"))

    return app


app = build_app()
