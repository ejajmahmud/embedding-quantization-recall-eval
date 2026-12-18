"""Embedding Quantization Recall Eval: benchmarks int8 and 1-bit binary vector quantization."""
from .core import (
    ModeEvalMetrics,
    QuantEvalError,
    QuantEvalReport,
    dequantize_int8,
    evaluate_quantization,
    quantize_binary,
    quantize_int8_symmetric,
)

__version__ = "0.1.0"
__all__ = [
    "ModeEvalMetrics",
    "QuantEvalError",
    "QuantEvalReport",
    "dequantize_int8",
    "evaluate_quantization",
    "quantize_binary",
    "quantize_int8_symmetric",
]
