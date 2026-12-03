"""Structured error taxonomy. No silent swallowing: every failure mode maps to a code."""
class AegisError(Exception):
    code = "internal_error"
    http_status = 500
    retryable = False
    def __init__(self, message: str, **ctx):
        super().__init__(message)
        self.message = message
        self.ctx = ctx
    def to_dict(self):
        return {"error": {"code": self.code, "message": self.message,
                          "retryable": self.retryable, "context": self.ctx}}

class InvalidModelError(AegisError):
    code = "invalid_model"; http_status = 400
class MalformedRequestError(AegisError):
    code = "malformed_request"; http_status = 400
class RateLimitedError(AegisError):
    code = "rate_limited"; http_status = 429; retryable = True
class QueueOverloadError(AegisError):
    code = "queue_overload"; http_status = 429; retryable = True
class RequestTimeoutError(AegisError):
    code = "request_timeout"; http_status = 504; retryable = True
class WorkerUnavailableError(AegisError):
    code = "worker_unavailable"; http_status = 503; retryable = True
class ModelLoadError(AegisError):
    code = "model_load_failed"; http_status = 503; retryable = True
class GPUOOMError(AegisError):
    code = "gpu_out_of_memory"; http_status = 503; retryable = True
class BatchTimeoutError(AegisError):
    code = "batch_formation_timeout"; http_status = 503; retryable = True
class CacheCorruptionError(AegisError):
    code = "cache_corruption"; http_status = 500
class BackendUnavailableError(AegisError):
    code = "backend_unavailable"; http_status = 503; retryable = True
