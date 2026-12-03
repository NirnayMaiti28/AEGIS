# Failure model

| Failure                | Detection            | Response                                  |
|------------------------|----------------------|-------------------------------------------|
| Worker death           | heartbeat timeout    | deregister, requeue in-flight, 503 if none |
| Model load failure     | load error           | structured `model_load_failed`, 503       |
| GPU OOM (KV)           | allocation failure   | LRU eviction, then `gpu_out_of_memory`    |
| Request timeout        | per-request deadline | `request_timeout`, 504                    |
| Queue overload         | depth >= max_depth   | load shed, HTTP 429                       |
| Redis failure          | op exception         | degrade to memory LRU, logged, not silent |
| Invalid model          | registry lookup      | 400 `invalid_model`                       |
| Malformed request      | pydantic             | 422                                       |
| Batch formation error  | exception in loop    | logged, loop continues                    |
| Cache corruption       | JSON decode error    | entry evicted, `cache_corruption`         |

Recovery: a restarted worker re-registers (or heartbeats back) and rejoins the
routing pool automatically. See test_worker_manager.py and
test_integration.py::test_worker_failure_and_recovery.
