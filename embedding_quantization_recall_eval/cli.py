"""CLI entrypoint for embedding-quantization-recall-eval."""
import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import List, Optional

from .core import QuantEvalError, evaluate_quantization


def _demo_data(dims: int = 32, corpus_n: int = 40, queries_n: int = 6) -> tuple:
    rng = random.Random(42)

    def _unit_vec() -> List[float]:
        raw = [rng.gauss(0.0, 1.0) for _ in range(dims)]
        n = math.sqrt(sum(x * x for x in raw)) or 1.0
        return [round(x / n, 5) for x in raw]

    corpus = [_unit_vec() for _ in range(corpus_n)]
    queries = []
    for i in range(queries_n):
        base = corpus[i * 5]
        noisy = [b + rng.gauss(0.0, 0.12) for b in base]
        n = math.sqrt(sum(x * x for x in noisy)) or 1.0
        queries.append([round(x / n, 5) for x in noisy])
    return corpus, queries


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="embedding-quantization-recall-eval",
        description="Benchmark int8 and 1-bit binary quantization recall@K and compression ratios.",
    )
    parser.add_argument("--demo", action="store_true", help="Run deterministic synthetic embedding benchmark")
    parser.add_argument("--input", type=str, help="Path to JSON file {corpus, queries, top_k?, binary_oversample_factor?}")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K recall cutoff")
    args = parser.parse_args(argv)

    if args.demo:
        corpus, queries = _demo_data()
        rep = evaluate_quantization(corpus, queries, top_k=args.top_k, binary_oversample_factor=2)
        print(json.dumps({"demo": True, "report": rep.to_dict()}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <file.json> or --demo")

    try:
        data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        rep = evaluate_quantization(
            corpus=data["corpus"],
            queries=data["queries"],
            top_k=int(data.get("top_k", args.top_k)),
            binary_oversample_factor=int(data.get("binary_oversample_factor", 2)),
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, QuantEvalError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(rep.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
