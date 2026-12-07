# TextRAG-Lab

TextRAG-Lab is a fully Python-based GUI application for benchmarking text-only Retrieval-Augmented Generation techniques.

## Main goal

Users should be able to:
1. Select a small dataset.
2. Download the dataset only when needed.
3. Create chunks only when missing.
4. Build BM25 or FAISS index only when missing.
5. Select a RAG technique.
6. Select benchmark metrics.
7. Run experiments.
8. Compare techniques.
9. Export CSV, JSONL, Markdown RAG Card, and LaTeX table.
10. Upload a custom RAG technique plugin.

## Scope

Only text-based RAG techniques.
No multimodal RAG.

## Initial techniques

1. No-RAG
2. BM25-RAG
3. Dense-RAG
4. Hybrid-RAG
5. Rerank-RAG
6. HyDE-RAG

## Initial datasets

Use only small versions:

1. ToyRAG-Demo
2. SQuAD-mini
3. HotpotQA-mini
4. OpenBookQA-mini
5. SciFact-mini
6. PubMedQA-mini

## GUI

Use Streamlit only.

## Backend

Use clean modular Python code. Do not place experiment logic directly inside app.py.

## Storage

datasets/
chunks/
indexes/
runs/
plugins/
registry/

## Registries

Use YAML files:

registry/datasets.yaml
registry/techniques.yaml
registry/benchmarks.yaml

## Important design rule

The app must check whether dataset, chunks, and indexes already exist. If they exist, reuse them. If missing, show button to create/download them.