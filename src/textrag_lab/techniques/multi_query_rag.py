"""Multi-query RAG technique using deterministic query expansion over BM25."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.retrieval.bm25_retriever import RetrieverError, load_bm25_retriever, tokenize
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt


MOCK_ANSWER = "Mock answer using multi-query retrieved context"
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


class MultiQueryRAGTechnique(BaseTechnique):
    """Retrieve with multiple query variants and merge the ranked results."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run multi-query BM25 retrieval for one question."""
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError("Multi-query RAG requires config['index_path'].")

        top_k = int(config.get("top_k", 5))
        retriever = load_bm25_retriever(Path(index_path))
        query_variants = build_query_variants(question)
        per_query_k = max(top_k, 5)
        result_sets = [
            (variant, retriever.search(variant, per_query_k))
            for variant in query_variants
        ]
        retrieved_docs = merge_multi_query_results(result_sets, top_k)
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
                "technique": "Multi-query RAG",
                "question": question,
                "query_variants": query_variants,
                "generator": generator_name,
                "model": config.get("model"),
                "index_path": str(index_path),
                "top_k": top_k,
                "per_query_k": per_query_k,
            },
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Multi-query RAG for one question."""
    return MultiQueryRAGTechnique().run_query(question, config)


def build_query_variants(question: str) -> list[str]:
    """Create deterministic query variants without requiring an LLM call."""
    cleaned = " ".join(question.strip().split())
    tokens = [token for token in tokenize(cleaned) if token not in STOPWORDS]
    variants = [cleaned]

    if tokens:
        variants.append(" ".join(tokens))
    if len(tokens) >= 3:
        variants.append(" ".join(tokens[:3]))
    if len(tokens) >= 5:
        variants.append(" ".join(tokens[-5:]))

    unique_variants = []
    for variant in variants:
        if variant and variant not in unique_variants:
            unique_variants.append(variant)
    return unique_variants


def merge_multi_query_results(
    result_sets: list[tuple[str, list[dict[str, Any]]]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Merge per-query retrieval lists with reciprocal rank scoring."""
    merged: dict[str, dict[str, Any]] = {}

    for query_variant, results in result_sets:
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]
            existing = merged.setdefault(
                chunk_id,
                {
                    **result,
                    "score": 0.0,
                    "raw_scores": [],
                    "matched_queries": [],
                },
            )
            existing["score"] += 1.0 / (rank + 60)
            existing["raw_scores"].append(float(result.get("score", 0.0)))
            existing["matched_queries"].append(query_variant)

    return sorted(merged.values(), key=lambda result: result["score"], reverse=True)[:top_k]
