"""Structured JSON logging."""
import json, logging, sys, time

class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": round(time.time(), 6), "level": record.levelname,
                   "logger": record.name, "msg": record.getMessage()}
        for k in ("request_id", "trace_id", "worker_id", "component"):
            if hasattr(record, k):
                payload[k] = getattr(record, k)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(JSONFormatter())
        logger.addHandler(h)
        logger.setLevel(level)
        logger.propagate = False
    return logger

def audit_logger():
    return get_logger("aegis.audit")
