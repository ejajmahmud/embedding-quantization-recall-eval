"""Unit tests for embedding-quantization-recall-eval."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from embedding_quantization_recall_eval import (
    QuantEvalError,
    dequantize_int8,
    evaluate_quantization,
    quantize_binary,
    quantize_int8_symmetric,
)
from embedding_quantization_recall_eval.cli import main as cli_main


class TestEmbeddingQuantizationRecallEval(unittest.TestCase):
    def test_int8_symmetric_roundtrip_and_zero_vector(self) -> None:
        q, scale = quantize_int8_symmetric([1.0, -0.5, 0.0, 0.25])
        deq = dequantize_int8(q, scale)
        self.assertEqual(len(deq), 4)
        self.assertAlmostEqual(deq[0], 1.0, places=2)
        self.assertAlmostEqual(deq[1], -0.5, places=2)

        zq, zscale = quantize_int8_symmetric([0.0, 0.0, 0.0])
        self.assertEqual(zq, [0, 0, 0])
        self.assertEqual(zscale, 1.0)

    def test_binary_sign_quantization(self) -> None:
        bits = quantize_binary([0.4, -0.1, 0.0, -2.5])
        self.assertEqual(bits, [1, 0, 1, 0])

    def test_evaluate_quantization_recall_and_compression(self) -> None:
        corpus = [
            [1.0, 0.2, -0.1, 0.0, 0.5, -0.4, 0.3, 0.1],
            [-0.9, -0.3, 0.4, 0.2, -0.6, 0.5, -0.2, -0.1],
            [0.95, 0.18, -0.12, 0.05, 0.48, -0.35, 0.28, 0.12],
            [-0.1, 0.9, 0.2, -0.5, 0.1, 0.4, -0.7, 0.3],
        ]
        queries = [[0.98, 0.19, -0.11, 0.02, 0.49, -0.38, 0.29, 0.11]]
        rep = evaluate_quantization(corpus, queries, top_k=2, binary_oversample_factor=2)
        self.assertEqual(rep.int8.recall_at_k, 1.0)
        self.assertGreaterEqual(rep.binary.rescored_recall_at_k, rep.binary.recall_at_k)
        self.assertGreater(rep.binary.compression_ratio, rep.int8.compression_ratio)
        self.assertEqual(rep.float32_bytes_per_vector, 32)

    def test_rejects_mismatched_dimensions_and_empty_inputs(self) -> None:
        with self.assertRaises(QuantEvalError):
            evaluate_quantization([], [[1.0, 2.0]])
        with self.assertRaises(QuantEvalError):
            evaluate_quantization([[1.0, 2.0]], [[1.0, 2.0, 3.0]])
        with self.assertRaises(QuantEvalError):
            evaluate_quantization([[1.0, 2.0]], [[1.0, 2.0]], top_k=0)

    def test_oversampling_improves_or_matches_raw_binary_recall(self) -> None:
        corpus = [
            [0.9, 0.8, 0.1, 0.1, -0.2, -0.3, 0.4, 0.5],
            [0.9, 0.1, 0.8, 0.1, -0.2, -0.3, 0.4, 0.5],
            [0.1, 0.1, 0.1, 0.9, 0.9, 0.9, -0.4, -0.5],
            [-0.9, -0.8, -0.1, -0.1, 0.2, 0.3, -0.4, -0.5],
        ]
        queries = [[0.95, 0.85, 0.05, 0.05, -0.2, -0.3, 0.4, 0.5]]
        rep = evaluate_quantization(corpus, queries, top_k=1, binary_oversample_factor=3)
        self.assertGreaterEqual(rep.binary.rescored_recall_at_k, rep.binary.recall_at_k)

    def test_cli_demo_and_input_file(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["demo"])
        self.assertIn("int8", parsed["report"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "vecs.json"
            p.write_text(
                json.dumps(
                    {
                        "corpus": [[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, -0.5, 0.5]],
                        "queries": [[0.9, 0.1, 0.4, -0.4]],
                        "top_k": 1,
                    }
                ),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(out.getvalue())["int8"]["recall_at_k"], 1.0)
