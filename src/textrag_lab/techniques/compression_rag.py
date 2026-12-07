"""Compression RAG with BM25, dense, or hybrid candidate retrieval."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from textrag_lab.evaluation.compression_metrics import (
    compression_ratio,
    count_context_tokens,
)
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.retrieval.bm25_retriever import RetrieverError, load_bm25_retriever
from textrag_lab.retrieval.dense_retriever import load_dense_retriever
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt
from textrag_lab.techniques.hybrid_rag import merge_results


MOCK_ANSWER = "Mock answer using compressed retrieved context"
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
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


class CompressionRAGTechnique(BaseTechnique):
    """Retrieve candidate chunks, compress them, then generate from compressed context."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run Compression RAG for one query."""
        top_k = int(config.get("top_k", 5))
        candidate_count = max(top_k, int(config.get("candidate_count", top_k * 3)))
        retriever_type = str(config.get("retriever_type", "bm25"))
        retrieval_backend = str(config.get("retrieval_backend", retriever_type))
        compression_mode = str(config.get("compression_mode", "extractive_sentence"))
        max_context_tokens = int(config.get("max_context_tokens", 160))
        target_ratio = clamp_ratio(float(config.get("compression_ratio", 0.5)))

        candidate_docs = retrieve_candidates(
            question=question,
            config=config,
            retriever_type=retrieval_backend,
            candidate_count=candidate_count,
        )
        original_tokens = count_context_tokens(candidate_docs)
        effective_max_context_tokens = min(
            max_context_tokens,
            max(1, int(original_tokens * target_ratio)),
            max(1, original_tokens),
        )
        compression_result = compress_retrieved_docs(
            question=question,
            retrieved_docs=candidate_docs,
            mode=compression_mode,
            max_context_tokens=effective_max_context_tokens,
        )
        compressed_context = compression_result["compressed_context"]
        compressed_docs = [
            {
                "chunk_id": "compressed_context",
                "doc_id": "compressed_context",
                "title": "Compressed context",
                "text": compressed_context,
                "source": "compression",
            }
        ]
        citations = [doc["chunk_id"] for doc in candidate_docs[:top_k]]
        generator_name = str(config.get("generator", "mock"))
        answer = MOCK_ANSWER

        if is_real_generator_mode(generator_name):
            prompt = build_answer_prompt(question, compressed_docs, config)
            generator = make_configured_generator(config)
            answer = generator.generate(prompt)

        compressed_tokens = count_context_tokens(compressed_context)
        observed_ratio = compression_ratio(original_tokens, compressed_tokens)
        return make_result(
            answer=answer,
            retrieved_docs=candidate_docs,
            citations=citations,
            metadata={
                "technique": "Compression RAG",
                "question": question,
                "generator": generator_name,
                "model": config.get("model"),
                "retriever_type": retrieval_backend,
                "retrieval_backend": retrieval_backend,
                "top_k": top_k,
                "candidate_count": candidate_count,
                "number_of_candidate_chunks": candidate_count,
                "compression_mode": compression_mode,
                "max_context_tokens": max_context_tokens,
                "target_compression_ratio": target_ratio,
                "effective_max_context_tokens": effective_max_context_tokens,
                "compressed_context": compressed_context,
                "original_context_tokens": original_tokens,
                "compressed_context_tokens": compressed_tokens,
                "compression_ratio": observed_ratio,
                "number_of_original_chunks": len(candidate_docs),
                "number_of_compressed_sentences": compression_result[
                    "number_of_compressed_sentences"
                ],
                "compression": {
                    "original_context_tokens": original_tokens,
                    "compressed_context_tokens": compressed_tokens,
                    "compression_ratio": observed_ratio,
                    "number_of_original_chunks": len(candidate_docs),
                    "number_of_compressed_sentences": compression_result[
                        "number_of_compressed_sentences"
                    ],
                },
            },
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Compression RAG for one question."""
    return CompressionRAGTechnique().run_query(question, config)


def retrieve_candidates(
    question: str,
    config: dict[str, Any],
    retriever_type: str,
    candidate_count: int,
) -> list[dict[str, Any]]:
    """Retrieve candidate chunks using the selected backend."""
    if retriever_type == "bm25":
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError("Compression RAG with BM25 requires config['index_path'].")
        return annotate_backend(
            load_bm25_retriever(Path(index_path)).search(question, candidate_count),
            "bm25",
        )

    if retriever_type == "dense":
        return annotate_backend(
            load_compression_dense_retriever(config).search(question, candidate_count),
            "dense",
        )

    if retriever_type == "hybrid":
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError(
                "Compression RAG with hybrid retrieval requires config['index_path']."
            )
        bm25_results = load_bm25_retriever(Path(index_path)).search(
            question,
            candidate_count,
        )
        dense_results = load_compression_dense_retriever(config).search(
            question,
            candidate_count,
        )
        return annotate_backend(
            merge_results(
                bm25_results,
                dense_results,
                candidate_count,
                bm25_weight=float(config.get("bm25_weight", 0.5)),
                dense_weight=float(config.get("dense_weight", 0.5)),
            ),
            "hybrid",
        )

    raise RetrieverError("Compression RAG retriever must be one of: bm25, dense, hybrid.")


def load_compression_dense_retriever(config: dict[str, Any]) -> Any:
    """Load the dense retriever required for dense or hybrid compression retrieval."""
    dense_index_path = config.get("dense_index_path")
    dense_metadata_path = config.get("dense_metadata_path")
    if not dense_index_path:
        raise RetrieverError("Compression RAG with dense requires config['dense_index_path'].")
    if not dense_metadata_path:
        raise RetrieverError(
            "Compression RAG with dense requires config['dense_metadata_path']."
        )
    return load_dense_retriever(Path(dense_index_path), Path(dense_metadata_path))


def annotate_backend(
    retrieved_docs: list[dict[str, Any]],
    retriever_type: str,
) -> list[dict[str, Any]]:
    """Annotate retrieved documents with the compression candidate backend."""
    annotated = []
    for doc in retrieved_docs:
        row = doc.copy()
        row["compression_retriever"] = retriever_type
        annotated.append(row)
    return annotated


def compress_retrieved_docs(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    mode: str,
    max_context_tokens: int,
) -> dict[str, Any]:
    """Compress retrieved chunks into a token-bounded context string."""
    sentences = ranked_sentences(question, retrieved_docs, mode)
    if not sentences:
        return {"compressed_context": "", "number_of_compressed_sentences": 0}

    selected: list[tuple[int, str]] = []
    used_tokens = 0
    for original_index, sentence in sentences:
        tokens = sentence.split()
        if not tokens:
            continue
        if used_tokens >= max_context_tokens:
            break
        remaining = max_context_tokens - used_tokens
        if len(tokens) > remaining:
            if remaining < min(4, len(tokens)):
                break
            sentence = " ".join(tokens[:remaining])
            tokens = sentence.split()
        selected.append((original_index, sentence))
        used_tokens += len(tokens)

    if mode == "keyword_overlap":
        selected.sort(key=lambda item: item[0])
    return {
        "compressed_context": " ".join(sentence for _, sentence in selected),
        "number_of_compressed_sentences": len(selected),
    }


def ranked_sentences(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    mode: str,
) -> list[tuple[int, str]]:
    """Return sentence candidates in the order implied by the compression mode."""
    sentence_rows = []
    original_index = 0
    for doc_rank, doc in enumerate(retrieved_docs):
        title = str(doc.get("title", "")).strip()
        text = str(doc.get("text", "")).strip()
        prefix = f"[{doc.get('chunk_id', '')}] {title}".strip()
        for sentence_position, sentence in enumerate(split_sentences(text)):
            sentence_rows.append(
                {
                    "original_index": original_index,
                    "doc_rank": doc_rank,
                    "sentence_position": sentence_position,
                    "text": f"{prefix}: {sentence}" if prefix else sentence,
                }
            )
            original_index += 1

    if mode == "extractive_sentence":
        query_terms = keyword_terms(question)
        sentence_rows.sort(
            key=lambda row: (
                -overlap_count(query_terms, str(row["text"])),
                row["doc_rank"],
                row["sentence_position"],
            )
        )
    elif mode == "top_sentences":
        sentence_rows.sort(
            key=lambda row: (
                row["doc_rank"],
                row["sentence_position"],
            )
        )
    elif mode == "keyword_overlap":
        query_terms = keyword_terms(question)
        sentence_rows.sort(
            key=lambda row: (
                -overlap_count(query_terms, str(row["text"])),
                row["doc_rank"],
                row["sentence_position"],
            )
        )
    else:
        raise RetrieverError(
            "compression_mode must be one of: extractive_sentence, top_sentences, keyword_overlap."
        )

    return [
        (int(row["original_index"]), str(row["text"]))
        for row in sentence_rows
    ]


def split_sentences(text: str) -> list[str]:
    """Split text into compact sentence-like spans."""
    spans = re.split(r"(?<=[.!?])\s+", text)
    return [span.strip() for span in spans if span.strip()]


def keyword_terms(text: str) -> set[str]:
    """Return normalized non-stopword terms."""
    return {
        token
        for token in re.findall(r"[A-Za-z0-9]+", text.lower())
        if token not in STOPWORDS and len(token) > 1
    }


def overlap_count(query_terms: set[str], text: str) -> int:
    """Count query keyword overlap with text."""
    return len(query_terms & keyword_terms(text))


def clamp_ratio(value: float) -> float:
    """Clamp a target compression ratio to a useful token-budget range."""
    if value <= 0:
        return 0.1
    if value > 1:
        return 1.0
    return value
