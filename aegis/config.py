"""AEGIS configuration loading. YAML + environment variable overrides."""
import os
import yaml

_DEFAULT = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")

def load_config(path: str | None = None) -> dict:
    path = path or os.environ.get("AEGIS_CONFIG") or _DEFAULT
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # Environment overrides (secrets never in git-committed files)
    env = os.environ
    if env.get("AEGIS_EXECUTION_MODE"):
        cfg["execution_mode"] = env["AEGIS_EXECUTION_MODE"]
    if env.get("AEGIS_API_KEY"):
        cfg.setdefault("security", {})["api_key"] = env["AEGIS_API_KEY"]
    if env.get("AEGIS_TIME_SCALE"):
        cfg["time_scale"] = float(env["AEGIS_TIME_SCALE"])
    # execution_mode: gpu | cpu | simulation | auto (auto detects GPU availability)
    cfg.setdefault("execution_mode", "simulation")
    cfg.setdefault("seed", 42)
    cfg.setdefault("time_scale", 1.0)
    return cfg

def load_models(path: str | None = None) -> dict:
    path = path or os.path.join(os.path.dirname(__file__), "..", "configs", "models.yaml")
    with open(path) as f:
        return yaml.safe_load(f)
