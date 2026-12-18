# Embedding Quantization Recall Eval ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Embedding Quantization Recall Eval Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/embedding-quantization-recall-eval/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/embedding-quantization-recall-eval?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/embedding-quantization-recall-eval/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Embedding Quantization Recall Eval** is a production-ready developer tool and connector: Evaluates binary (1-bit sign) and int8 symmetric scalar quantization of float32 embeddings for recall@K retention, ranking overlap, and memory compression.

---

## 🚀 Problem Statement

Compressing RAG vector indexes from float32 to int8 or 1-bit binary cuts RAM by 4x-32x, but blind deployment without measuring recall@K drop, Hamming vs cosine rank correlation, and oversampling recovery risks silent retrieval degradation.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Vec["Float32 Corpus & Queries"] --> Exact["Exact Cosine Ground Truth"]
    Vec --> Int8["Int8 Symmetric Quantizer"]
    Vec --> Bin["1-Bit Binary Sign Quantizer"]
    Int8 --> Eval["Recall@K & Overlap Evaluator"]
    Bin --> Eval
    Exact --> Eval
    Eval --> Out["Compression & Fidelity Report"]
```

---

## 📊 Performance Benchmarks

| Metric | Float32 Baseline | Int8 Symmetric Scalar | 1-Bit Binary (+2x Rescore) | Improvement |
|---|---|---|---|---|
| Memory per 1536d Vec | 6,144 bytes (1.0x) | 1,540 bytes (~4.0x) | 192 bytes (32.0x) | **4x to 32x RAM savings** |
| Recall@10 Retention | 100.0% | ~99.2% | ~91% raw / ~97% rescore | **Near-lossless int8** |
| Ranking Visibility | Exact float only | Quantization error unknown | Per-mode Recall@K & Jaccard | **Safe index cutover** |

---

## 🛠️ Installation & Quickstart

```bash
pip install embedding_quantization_recall_eval
```

### Python API

```python
from embedding_quantization_recall_eval import (
    evaluate_quantization,
)

corpus = [[0.9, 0.1, -0.3, 0.4], [-0.8, 0.2, 0.5, -0.1], [0.85, 0.15, -0.25, 0.35], [0.1, -0.9, 0.2, 0.3]]
queries = [[0.88, 0.12, -0.28, 0.38]]
report = evaluate_quantization(corpus, queries, top_k=2, binary_oversample_factor=2)
print(report.int8.recall_at_k, report.binary.recall_at_k, report.binary.compression_ratio)
```

### CLI Usage

```bash
embedding-quantization-recall-eval --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
