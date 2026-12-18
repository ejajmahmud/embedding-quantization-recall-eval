"""Pure-Python int8 symmetric and 1-bit binary embedding quantization recall evaluator."""
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


class QuantEvalError(ValueError):
    """Raised when embedding matrices or evaluation parameters are invalid."""


@dataclass(frozen=True)
class ModeEvalMetrics:
    """Recall, ranking overlap, and memory compression metrics for one quantization mode."""

    mode: str
    recall_at_k: float
    rescored_recall_at_k: float
    mean_jaccard_overlap: float
    bytes_per_vector: int
    compression_ratio: float
    mean_cosine_mae: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "recall_at_k": round(self.recall_at_k, 4),
            "rescored_recall_at_k": round(self.rescored_recall_at_k, 4),
            "mean_jaccard_overlap": round(self.mean_jaccard_overlap, 4),
            "bytes_per_vector": self.bytes_per_vector,
            "compression_ratio": round(self.compression_ratio, 2),
            "mean_cosine_mae": round(self.mean_cosine_mae, 6),
        }


@dataclass(frozen=True)
class QuantEvalReport:
    """Combined float32 vs int8 vs binary quantization evaluation report."""

    corpus_size: int
    query_count: int
    dimensions: int
    top_k: int
    binary_oversample_factor: int
    float32_bytes_per_vector: int
    int8: ModeEvalMetrics
    binary: ModeEvalMetrics

    def to_dict(self) -> Dict[str, Any]:
        return {
            "corpus_size": self.corpus_size,
            "query_count": self.query_count,
            "dimensions": self.dimensions,
            "top_k": self.top_k,
            "binary_oversample_factor": self.binary_oversample_factor,
            "float32_bytes_per_vector": self.float32_bytes_per_vector,
            "int8": self.int8.to_dict(),
            "binary": self.binary.to_dict(),
        }


def _validate_matrix(vectors: Sequence[Sequence[float]], label: str) -> Tuple[List[List[float]], int]:
    if not vectors:
        raise QuantEvalError(f"{label} must be non-empty")
    dims = len(vectors[0])
    if dims == 0:
        raise QuantEvalError(f"{label} embedding dimension must be > 0")
    out: List[List[float]] = []
    for i, row in enumerate(vectors):
        if len(row) != dims:
            raise QuantEvalError(f"{label}[{i}] has dimension {len(row)}, expected {dims}")
        out.append([float(x) for x in row])
    return out, dims


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = _norm(a)
    nb = _norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def quantize_int8_symmetric(vector: Sequence[float]) -> Tuple[List[int], float]:
    """Quantize a float vector into symmetric int8 [-127, 127] plus float32 scale."""
    max_abs = max((abs(x) for x in vector), default=0.0)
    if max_abs == 0.0:
        return [0] * len(vector), 1.0
    scale = max_abs / 127.0
    q = [max(-127, min(127, int(round(x / scale)))) for x in vector]
    return q, scale


def dequantize_int8(qvec: Sequence[int], scale: float) -> List[float]:
    return [float(q) * scale for q in qvec]


def quantize_binary(vector: Sequence[float]) -> List[int]:
    """Quantize a float vector into 1-bit sign array (1 for >= 0, 0 for < 0)."""
    return [1 if x >= 0.0 else 0 for x in vector]


def _hamming_similarity(a_bits: Sequence[int], b_bits: Sequence[int]) -> int:
    # Return matching bits count (dims - hamming_distance)
    return sum(1 for x, y in zip(a_bits, b_bits) if x == y)


def evaluate_quantization(
    corpus: Sequence[Sequence[float]],
    queries: Sequence[Sequence[float]],
    top_k: int = 5,
    binary_oversample_factor: int = 2,
) -> QuantEvalReport:
    """Evaluate int8 and binary quantization recall@K, overlap, and compression."""
    c_mat, dims = _validate_matrix(corpus, "corpus")
    q_mat, q_dims = _validate_matrix(queries, "queries")
    if q_dims != dims:
        raise QuantEvalError(f"Query dim {q_dims} != corpus dim {dims}")
    if top_k <= 0:
        raise QuantEvalError("top_k must be positive")
    if binary_oversample_factor <= 0:
        raise QuantEvalError("binary_oversample_factor must be positive")

    k = min(top_k, len(c_mat))
    cand_k = min(len(c_mat), k * binary_oversample_factor)

    # Pre-quantize corpus
    c_int8 = [quantize_int8_symmetric(v) for v in c_mat]
    c_deq = [dequantize_int8(q, s) for q, s in c_int8]
    c_bin = [quantize_binary(v) for v in c_mat]

    int8_recalls: List[float] = []
    int8_jaccards: List[float] = []
    int8_maes: List[float] = []

    bin_recalls: List[float] = []
    bin_rescored_recalls: List[float] = []
    bin_jaccards: List[float] = []
    bin_maes: List[float] = []

    for q in q_mat:
        exact_scores = [(_cosine(q, c_mat[i]), i) for i in range(len(c_mat))]
        exact_scores.sort(key=lambda item: (-item[0], item[1]))
        truth = [idx for _, idx in exact_scores[:k]]
        truth_set = set(truth)

        # Int8 evaluation (dot product on quantized query/corpus)
        qq_i8, qs_i8 = quantize_int8_symmetric(q)
        q_deq = dequantize_int8(qq_i8, qs_i8)
        int8_scores: List[Tuple[float, int]] = []
        for i in range(len(c_mat)):
            cos_i8 = _cosine(q_deq, c_deq[i])
            int8_scores.append((cos_i8, i))
            int8_maes.append(abs(_cosine(q, c_mat[i]) - cos_i8))
        int8_scores.sort(key=lambda item: (-item[0], item[1]))
        pred_i8 = [idx for _, idx in int8_scores[:k]]
        pred_i8_set = set(pred_i8)
        int8_recalls.append(len(truth_set & pred_i8_set) / k)
        int8_jaccards.append(len(truth_set & pred_i8_set) / max(1, len(truth_set | pred_i8_set)))

        # Binary evaluation (Hamming similarity + optional float32 rescore)
        q_bin = quantize_binary(q)
        bin_scores: List[Tuple[float, int]] = []
        for i in range(len(c_mat)):
            sim_bits = _hamming_similarity(q_bin, c_bin[i])
            # Approximate cosine via (2*matches/D - 1)
            approx_cos = (2.0 * sim_bits / dims) - 1.0
            bin_scores.append((approx_cos, i))
            bin_maes.append(abs(_cosine(q, c_mat[i]) - approx_cos))
        bin_scores.sort(key=lambda item: (-item[0], item[1]))
        pred_bin = [idx for _, idx in bin_scores[:k]]
        pred_bin_set = set(pred_bin)
        bin_recalls.append(len(truth_set & pred_bin_set) / k)
        bin_jaccards.append(len(truth_set & pred_bin_set) / max(1, len(truth_set | pred_bin_set)))

        # Oversample + exact rescore
        shortlist = [idx for _, idx in bin_scores[:cand_k]]
        rescored = sorted(((_cosine(q, c_mat[i]), i) for i in shortlist), key=lambda item: (-item[0], item[1]))
        rescored_top = {idx for _, idx in rescored[:k]}
        bin_rescored_recalls.append(len(truth_set & rescored_top) / k)

    f32_bytes = dims * 4
    i8_bytes = dims + 4  # int8 array + float32 scale
    bin_bytes = max(1, math.ceil(dims / 8))

    return QuantEvalReport(
        corpus_size=len(c_mat),
        query_count=len(q_mat),
        dimensions=dims,
        top_k=k,
        binary_oversample_factor=binary_oversample_factor,
        float32_bytes_per_vector=f32_bytes,
        int8=ModeEvalMetrics(
            mode="int8_symmetric",
            recall_at_k=sum(int8_recalls) / len(int8_recalls),
            rescored_recall_at_k=sum(int8_recalls) / len(int8_recalls),
            mean_jaccard_overlap=sum(int8_jaccards) / len(int8_jaccards),
            bytes_per_vector=i8_bytes,
            compression_ratio=f32_bytes / i8_bytes,
            mean_cosine_mae=sum(int8_maes) / max(1, len(int8_maes)),
        ),
        binary=ModeEvalMetrics(
            mode="binary_1bit",
            recall_at_k=sum(bin_recalls) / len(bin_recalls),
            rescored_recall_at_k=sum(bin_rescored_recalls) / len(bin_rescored_recalls),
            mean_jaccard_overlap=sum(bin_jaccards) / len(bin_jaccards),
            bytes_per_vector=bin_bytes,
            compression_ratio=f32_bytes / bin_bytes,
            mean_cosine_mae=sum(bin_maes) / max(1, len(bin_maes)),
        ),
    )
