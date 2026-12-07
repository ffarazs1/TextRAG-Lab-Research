"""Iterative RAG with lightweight query refinement across retrieval rounds."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from textrag_lab.generation.base import BaseGenerator
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.retrieval.bm25_retriever import RetrieverError, load_bm25_retriever
from textrag_lab.retrieval.dense_retriever import load_dense_retriever
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt
from textrag_lab.techniques.hybrid_rag import merge_results


MOCK_FINAL_ANSWER = "Mock answer using iterative retrieved evidence"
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


class IterativeRAGTechnique(BaseTechnique):
    """Run multiple retrieval/refinement rounds before final answer generation."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run Iterative RAG for one question."""
        retrieval_backend = str(
            config.get("retrieval_backend") or config.get("retriever_type", "bm25")
        )
        max_iterations = clamp_int(config.get("max_iterations", 2), 1, 5)
        top_k_per_iteration = max(1, int(config.get("top_k_per_iteration", 5)))
        final_top_k = max(1, int(config.get("final_top_k", 5)))
        query_refinement_mode = str(
            config.get("query_refinement_mode", "keyword_refine")
        )
        evidence_merge_mode = str(config.get("evidence_merge_mode", "deduplicate"))
        generator_name = str(config.get("generator", "mock"))

        current_query = question
        iteration_queries: list[str] = []
        intermediate_answers: list[str] = []
        iteration_records: list[dict[str, Any]] = []
        all_retrieved_docs: list[dict[str, Any]] = []

        for iteration in range(1, max_iterations + 1):
            iteration_queries.append(current_query)
            retrieved_docs = retrieve_iteration_docs(
                query=current_query,
                config=config,
                retrieval_backend=retrieval_backend,
                top_k=top_k_per_iteration,
                iteration=iteration,
            )
            all_retrieved_docs.extend(retrieved_docs)
            intermediate_answer = generate_intermediate_answer(
                question=question,
                iteration_query=current_query,
                retrieved_docs=retrieved_docs,
                config=config,
                generator_name=generator_name,
            )
            intermediate_answers.append(intermediate_answer)
            iteration_records.append(
                {
                    "iteration": iteration,
                    "query": current_query,
                    "retrieved_docs": retrieved_docs,
                    "intermediate_answer": intermediate_answer,
                }
            )
            current_query = refine_query(
                original_question=question,
                previous_query=current_query,
                intermediate_answer=intermediate_answer,
                retrieved_docs=retrieved_docs,
                mode=query_refinement_mode,
                config=config,
                generator_name=generator_name,
            )

        final_evidence = select_final_evidence(
            all_retrieved_docs,
            evidence_merge_mode,
            final_top_k,
        )
        answer = MOCK_FINAL_ANSWER
        if is_real_generator_mode(generator_name):
            generator = make_openrouter_generator(config)
            answer = generator.generate(build_answer_prompt(question, final_evidence, config))

        citations = [doc["chunk_id"] for doc in final_evidence]
        unique_chunk_count = len({doc.get("chunk_id", "") for doc in all_retrieved_docs})
        duplicate_chunk_count = max(0, len(all_retrieved_docs) - unique_chunk_count)
        metadata = {
            "technique": "Iterative RAG",
            "question": question,
            "generator": generator_name,
            "model": config.get("model"),
            "retriever_type": retrieval_backend,
            "retrieval_backend": retrieval_backend,
            "max_iterations": max_iterations,
            "actual_iterations": len(iteration_records),
            "top_k_per_iteration": top_k_per_iteration,
            "query_refinement_mode": query_refinement_mode,
            "evidence_merge_mode": evidence_merge_mode,
            "iteration_queries": iteration_queries,
            "intermediate_answers": intermediate_answers,
            "iterations": iteration_records,
            "number_of_unique_chunks": unique_chunk_count,
            "unique_chunks_retrieved": unique_chunk_count,
            "duplicate_chunk_count": duplicate_chunk_count,
            "total_retrieved_chunks": len(all_retrieved_docs),
            "final_top_k": final_top_k,
            "final_selected_evidence": final_evidence,
            "final_answer": answer,
        }
        return make_result(
            answer=answer,
            retrieved_docs=final_evidence,
            citations=citations,
            metadata=metadata,
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Iterative RAG for one question."""
    return IterativeRAGTechnique().run_query(question, config)


def retrieve_iteration_docs(
    query: str,
    config: dict[str, Any],
    retrieval_backend: str,
    top_k: int,
    iteration: int,
) -> list[dict[str, Any]]:
    """Retrieve one iteration's evidence with BM25, dense, or hybrid retrieval."""
    if retrieval_backend == "bm25":
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError("Iterative RAG with BM25 requires config['index_path'].")
        docs = load_bm25_retriever(Path(index_path)).search(query, top_k)
    elif retrieval_backend == "dense":
        docs = load_iterative_dense_retriever(config).search(query, top_k)
    elif retrieval_backend == "hybrid":
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError("Iterative RAG with hybrid requires config['index_path'].")
        bm25_docs = load_bm25_retriever(Path(index_path)).search(query, top_k)
        dense_docs = load_iterative_dense_retriever(config).search(query, top_k)
        docs = merge_results(
            bm25_docs,
            dense_docs,
            top_k,
            bm25_weight=float(config.get("bm25_weight", 0.5)),
            dense_weight=float(config.get("dense_weight", 0.5)),
        )
    else:
        raise RetrieverError("Iterative RAG retriever must be one of: bm25, dense, hybrid.")

    annotated = []
    for doc in docs:
        row = doc.copy()
        row["iteration"] = iteration
        row["iterative_retriever"] = retrieval_backend
        annotated.append(row)
    return annotated


def load_iterative_dense_retriever(config: dict[str, Any]) -> Any:
    """Load the dense retriever required for dense or hybrid iterative retrieval."""
    dense_index_path = config.get("dense_index_path")
    dense_metadata_path = config.get("dense_metadata_path")
    if not dense_index_path:
        raise RetrieverError("Iterative RAG with dense requires config['dense_index_path'].")
    if not dense_metadata_path:
        raise RetrieverError(
            "Iterative RAG with dense requires config['dense_metadata_path']."
        )
    return load_dense_retriever(Path(dense_index_path), Path(dense_metadata_path))


def generate_intermediate_answer(
    question: str,
    iteration_query: str,
    retrieved_docs: list[dict[str, Any]],
    config: dict[str, Any],
    generator_name: str,
) -> str:
    """Generate or mock an intermediate answer from one iteration's evidence."""
    if is_real_generator_mode(generator_name):
        generator = make_openrouter_generator(config)
        return generator.generate(
            build_intermediate_prompt(question, iteration_query, retrieved_docs)
        )
    keywords = " ".join(top_keywords(question, retrieved_docs, limit=8))
    return f"Intermediate evidence summary for '{iteration_query}': {keywords}".strip()


def refine_query(
    original_question: str,
    previous_query: str,
    intermediate_answer: str,
    retrieved_docs: list[dict[str, Any]],
    mode: str,
    config: dict[str, Any],
    generator_name: str,
) -> str:
    """Build the next retrieval query using the configured refinement mode."""
    if mode == "append_previous_answer":
        return f"{original_question} {intermediate_answer}".strip()
    if mode == "keyword_refine":
        keywords = top_keywords(original_question, retrieved_docs, limit=10)
        return " ".join([original_question, *keywords]).strip()
    if mode == "generator_refine":
        if is_real_generator_mode(generator_name):
            generator = make_openrouter_generator(config)
            return generator.generate(
                build_refinement_prompt(
                    original_question,
                    previous_query,
                    intermediate_answer,
                    retrieved_docs,
                )
            ).strip()
        keywords = top_keywords(original_question, retrieved_docs, limit=10)
        return " ".join([original_question, intermediate_answer, *keywords]).strip()
    raise RetrieverError(
        "query_refinement_mode must be one of: generator_refine, append_previous_answer, keyword_refine."
    )


def select_final_evidence(
    retrieved_docs: list[dict[str, Any]],
    evidence_merge_mode: str,
    final_top_k: int,
) -> list[dict[str, Any]]:
    """Merge iteration evidence and select final context chunks."""
    if evidence_merge_mode == "keep_all":
        return retrieved_docs[:final_top_k]

    if evidence_merge_mode not in {"deduplicate", "rerank_final"}:
        raise RetrieverError(
            "evidence_merge_mode must be one of: deduplicate, keep_all, rerank_final."
        )

    deduplicated = deduplicate_docs(retrieved_docs)
    if evidence_merge_mode == "rerank_final":
        deduplicated.sort(
            key=lambda doc: (
                -float(doc.get("score", doc.get("combined_score", 0.0))),
                int(doc.get("iteration", 0)),
            )
        )
    return deduplicated[:final_top_k]


def deduplicate_docs(retrieved_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first occurrence of each chunk id."""
    seen: set[str] = set()
    unique_docs = []
    for doc in retrieved_docs:
        chunk_id = str(doc.get("chunk_id", ""))
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        unique_docs.append(doc)
    return unique_docs


def build_intermediate_prompt(
    question: str,
    iteration_query: str,
    retrieved_docs: list[dict[str, Any]],
) -> str:
    """Build the prompt for an intermediate answer/refinement summary."""
    context = format_context(retrieved_docs)
    return (
        "Use the evidence to draft a concise intermediate answer. "
        "This answer will be used to improve retrieval.\n\n"
        f"Original question: {question}\n"
        f"Current retrieval query: {iteration_query}\n\n"
        f"Evidence:\n{context}\n\n"
        "Intermediate answer:"
    )


def build_refinement_prompt(
    original_question: str,
    previous_query: str,
    intermediate_answer: str,
    retrieved_docs: list[dict[str, Any]],
) -> str:
    """Build the prompt for generator-based query refinement."""
    context = format_context(retrieved_docs)
    return (
        "Rewrite the retrieval query to find any missing evidence. "
        "Return only the improved search query.\n\n"
        f"Original question: {original_question}\n"
        f"Previous query: {previous_query}\n"
        f"Intermediate answer: {intermediate_answer}\n\n"
        f"Evidence:\n{context}\n\n"
        "Improved retrieval query:"
    )


def format_context(retrieved_docs: list[dict[str, Any]]) -> str:
    """Format retrieved docs for generator prompts."""
    blocks = []
    for doc in retrieved_docs:
        blocks.append(f"[{doc.get('chunk_id', '')}] {doc.get('title', '')}\n{doc.get('text', '')}")
    return "\n\n".join(blocks) or "No retrieved evidence."


def top_keywords(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    limit: int,
) -> list[str]:
    """Return important lightweight keywords from question and retrieved text."""
    question_terms = keyword_terms(question)
    counts: dict[str, int] = {}
    for term in question_terms:
        counts[term] = counts.get(term, 0) + 3
    for doc in retrieved_docs:
        for term in keyword_terms(str(doc.get("text", ""))):
            counts[term] = counts.get(term, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [term for term, _ in ranked[:limit]]


def keyword_terms(text: str) -> set[str]:
    """Return normalized lightweight keyword terms."""
    return {
        token
        for token in re.findall(r"[A-Za-z0-9]+", text.lower())
        if token not in STOPWORDS and len(token) > 1
    }


def make_openrouter_generator(config: dict[str, Any]) -> BaseGenerator:
    """Build a real generator from technique config."""
    return make_configured_generator(config)


def clamp_int(value: Any, minimum: int, maximum: int) -> int:
    """Clamp an integer setting."""
    return max(minimum, min(maximum, int(value)))
