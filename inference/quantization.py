"""Quantization deployment profiles.

SIMULATION constants (documented, not measured from physical GPUs):
- speedup: INT kernels run faster than FP16 on memory-bound decode
- cost factor: relative $/token from compute+memory footprint
- vram: weights footprint in GB, from parameter count
"""
QUANT_SPEEDUP = {"FP16": 1.0, "INT8": 1.6, "INT4": 2.2}
QUANT_COST = {"FP16": 1.0, "INT8": 0.7, "INT4": 0.5}
BYTES_PER_PARAM = {"FP16": 2.0, "INT8": 1.0, "INT4": 0.5}
QUALITY_PENALTY = {"FP16": 0.0, "INT8": 0.01, "INT4": 0.04}
SUPPORTED = tuple(QUANT_SPEEDUP)

def vram_gb(parameter_size_b: float, quantization: str) -> float:
    return round(parameter_size_b * BYTES_PER_PARAM[quantization] * 1.15, 2)  # +15% runtime overhead

def describe() -> dict:
    return {"speedup": QUANT_SPEEDUP, "cost_factor": QUANT_COST,
            "bytes_per_param": BYTES_PER_PARAM, "quality_penalty": QUALITY_PENALTY,
            "note": "Calibrated simulation constants, NOT hardware measurements."}
