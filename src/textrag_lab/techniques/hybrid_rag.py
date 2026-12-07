"""Hybrid-RAG technique combining BM25 and dense retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.retrieval.bm25_retriever import load_bm25_retriever
from textrag_lab.retrieval.dense_retriever import load_dense_retriever
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt


MOCK_ANSWER = "Mock answer using hybrid retrieved context"


class HybridRAGTechnique(BaseTechnique):
    """Retrieve with BM25 and dense retrievers, then merge ranked chunks."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run hybrid retrieval and return a mock or generated answer."""
        top_k = int(config.get("top_k", 5))
        bm25_retriever = load_bm25_retriever(Path(config["index_path"]))
        dense_retriever = load_dense_retriever(
            Path(config["dense_index_path"]),
            Path(config["dense_metadata_path"]),
        )

        bm25_results = bm25_retriever.search(question, top_k)
        dense_results = dense_retriever.search(question, top_k)
        bm25_weight = float(config.get("bm25_weight", 0.5))
        dense_weight = float(config.get("dense_weight", 0.5))
        retrieved_docs = merge_results(
            bm25_results,
            dense_results,
            top_k,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
        )
        citations = [doc["chunk_id"] for doc in retrieved_docs]
        generator_name = config.get("generator", "mock")
        answer = MOCK_ANSWER

        if is_real_generator_mode(generator_name):
            prompt = build_answer_prompt(question, retrieved_docs, config)
            generator = make_configured_generator(config)
            answer = generator.generate(prompt)

        return make_result(
            answer=answer,
            retrieved_docs=retrieved_docs,
            citations=citations,
            metadata={
                "technique": "Hybrid-RAG",
                "question": question,
                "generator": generator_name,
                "model": config.get("model"),
                "top_k": top_k,
                "bm25_weight": bm25_weight,
                "dense_weight": dense_weight,
                "bm25_index_path": str(config["index_path"]),
                "dense_index_path": str(config["dense_index_path"]),
                "dense_metadata_path": str(config["dense_metadata_path"]),
            },
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Hybrid-RAG for one question."""
    return HybridRAGTechnique().run_query(question, config)


def merge_results(
    bm25_results: list[dict[str, Any]],
    dense_results: list[dict[str, Any]],
    top_k: int,
    bm25_weight: float = 0.5,
    dense_weight: float = 0.5,
) -> list[dict[str, Any]]:
    """Normalize, merge, de-duplicate, and sort retrieval results."""
    merged: dict[str, dict[str, Any]] = {}
    source_weights = {"bm25": bm25_weight, "dense": dense_weight}

    for source, results in (
        ("bm25", normalize_scores(bm25_results)),
        ("dense", normalize_scores(dense_results)),
    ):
        for result in results:
            chunk_id = result["chunk_id"]
            existing = merged.setdefault(
                chunk_id,
                {
                    **{
                        key: value
                        for key, value in result.items()
                        if key not in {"score", "raw_score", "normalized_score"}
                    },
                    "bm25_score": 0.0,
                    "dense_score": 0.0,
                    "combined_score": 0.0,
                    "score": 0.0,
                    "source": source,
                    "_source_hits": [],
                },
            )
            normalized_score = float(result["normalized_score"])
            weighted_score = normalized_score * source_weights[source]
            existing[f"{source}_score"] = normalized_score
            existing["combined_score"] += weighted_score
            existing["score"] = existing["combined_score"]
            if source not in existing["_source_hits"]:
                existing["_source_hits"].append(source)
            if len(existing["_source_hits"]) == 2:
                existing["source"] = "both"
            else:
                existing["source"] = source

    ranked = sorted(
        merged.values(),
        key=lambda result: result["combined_score"],
        reverse=True,
    )[:top_k]
    for result in ranked:
        result.pop("_source_hits", None)
    return ranked


def normalize_scores(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Min-max normalize retriever scores within one result list."""
    if not results:
        return []

    scores = [float(result.get("score", 0.0)) for result in results]
    min_score = min(scores)
    max_score = max(scores)
    span = max_score - min_score

    normalized = []
    for result, score in zip(results, scores):
        row = result.copy()
        row["raw_score"] = score
        row["normalized_score"] = 1.0 if span == 0 else (score - min_score) / span
        normalized.append(row)

    return normalized
