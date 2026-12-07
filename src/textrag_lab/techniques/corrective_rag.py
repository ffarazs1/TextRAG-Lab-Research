"""Corrective RAG with lightweight evidence sufficiency checks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from textrag_lab.evaluation.evidence_sufficiency import (
    evaluate_evidence_sufficiency,
    keyword_terms,
)
from textrag_lab.generation.base import BaseGenerator
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.retrieval.bm25_retriever import RetrieverError, load_bm25_retriever
from textrag_lab.retrieval.dense_retriever import load_dense_retriever
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt
from textrag_lab.techniques.hybrid_rag import merge_results


ABSTENTION_ANSWER = "Insufficient evidence in the retrieved context to answer reliably."
MOCK_FINAL_ANSWER = "Mock answer using corrective retrieved evidence"


class CorrectiveRAGTechnique(BaseTechnique):
    """Retrieve evidence, test sufficiency, and correct weak retrieval."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run Corrective RAG for one question."""
        retrieval_backend = str(
            config.get("retrieval_backend") or config.get("retriever_type", "bm25")
        )
        evidence_check_mode = str(config.get("evidence_check_mode", "lexical_overlap"))
        correction_mode = str(config.get("correction_mode", "rewrite_query"))
        max_correction_rounds = clamp_int(config.get("max_correction_rounds", 1), 0, 3)
        sufficiency_threshold = float(config.get("sufficiency_threshold", 0.20))
        top_k_initial = max(1, int(config.get("top_k_initial", config.get("top_k", 5))))
        top_k_corrected = max(1, int(config.get("top_k_corrected", config.get("top_k", 5))))
        generator_name = str(config.get("generator", "mock"))
        generator = make_openrouter_generator(config) if is_real_generator_mode(generator_name) else None

        initial_docs = retrieve_docs(question, config, retrieval_backend, top_k_initial, "initial", 0)
        initial_check = evaluate_evidence_sufficiency(
            question,
            initial_docs,
            evidence_check_mode,
            sufficiency_threshold,
            generator=generator,
        )

        current_query = question
        current_docs = initial_docs
        current_check = initial_check
        corrected_queries: list[str] = []
        correction_steps: list[dict[str, Any]] = []

        for round_index in range(1, max_correction_rounds + 1):
            if bool(current_check["sufficient"]):
                break
            correction_query = build_corrected_query(
                question=question,
                current_query=current_query,
                retrieved_docs=current_docs,
                correction_mode=correction_mode,
                config=config,
                generator=generator,
            )
            corrected_queries.append(correction_query)
            corrected_backend = corrected_retrieval_backend(retrieval_backend, correction_mode)
            corrected_docs = retrieve_docs(
                correction_query,
                config,
                corrected_backend,
                top_k_corrected,
                "corrected",
                round_index,
            )
            corrected_check = evaluate_evidence_sufficiency(
                question,
                corrected_docs,
                evidence_check_mode,
                sufficiency_threshold,
                generator=generator,
            )
            correction_steps.append(
                {
                    "round": round_index,
                    "query": correction_query,
                    "retrieval_backend": corrected_backend,
                    "retrieved_docs": corrected_docs,
                    "sufficiency_score": corrected_check["score"],
                    "evidence_sufficient": corrected_check["sufficient"],
                    "reason": corrected_check["reason"],
                }
            )
            current_query = correction_query
            current_docs = corrected_docs
            current_check = corrected_check

        evidence_sufficient_initially = bool(initial_check["sufficient"])
        evidence_sufficient_finally = bool(current_check["sufficient"])
        abstained = (
            correction_mode == "abstain_if_insufficient"
            and not evidence_sufficient_finally
        )
        final_evidence = deduplicate_docs(current_docs if corrected_queries else initial_docs)
        answer = ABSTENTION_ANSWER if abstained else MOCK_FINAL_ANSWER
        if generator is not None and not abstained:
            answer = generator.generate(build_answer_prompt(question, final_evidence, config))

        citations = [doc["chunk_id"] for doc in final_evidence]
        metadata = {
            "technique": "Corrective RAG",
            "question": question,
            "generator": generator_name,
            "model": config.get("model"),
            "retriever_type": retrieval_backend,
            "retrieval_backend": retrieval_backend,
            "evidence_check_mode": evidence_check_mode,
            "correction_mode": correction_mode,
            "sufficiency_threshold": sufficiency_threshold,
            "top_k_initial": top_k_initial,
            "top_k_corrected": top_k_corrected,
            "max_correction_rounds": max_correction_rounds,
            "initial_retrieved_docs": initial_docs,
            "initial_sufficiency_score": float(initial_check["score"]),
            "initial_sufficiency_reason": initial_check["reason"],
            "evidence_sufficient_initially": evidence_sufficient_initially,
            "corrected_queries": corrected_queries,
            "correction_steps": correction_steps,
            "corrected_retrieved_docs": [
                step["retrieved_docs"] for step in correction_steps
            ],
            "final_selected_evidence": final_evidence,
            "final_sufficiency_score": float(current_check["score"]),
            "final_sufficiency_reason": current_check["reason"],
            "evidence_sufficient_finally": evidence_sufficient_finally,
            "correction_rounds_used": len(correction_steps),
            "abstained": abstained,
            "final_answer": answer,
        }
        return make_result(
            answer=answer,
            retrieved_docs=final_evidence,
            citations=citations,
            metadata=metadata,
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Corrective RAG for one query."""
    return CorrectiveRAGTechnique().run_query(question, config)


def retrieve_docs(
    query: str,
    config: dict[str, Any],
    retrieval_backend: str,
    top_k: int,
    stage: str,
    round_index: int,
) -> list[dict[str, Any]]:
    """Retrieve evidence with BM25, dense, or hybrid retrieval."""
    if retrieval_backend == "bm25":
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError("Corrective RAG with BM25 requires config['index_path'].")
        docs = load_bm25_retriever(Path(index_path)).search(query, top_k)
    elif retrieval_backend == "dense":
        docs = load_corrective_dense_retriever(config).search(query, top_k)
    elif retrieval_backend == "hybrid":
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError("Corrective RAG with hybrid requires config['index_path'].")
        bm25_docs = load_bm25_retriever(Path(index_path)).search(query, top_k)
        dense_docs = load_corrective_dense_retriever(config).search(query, top_k)
        docs = merge_results(
            bm25_docs,
            dense_docs,
            top_k,
            bm25_weight=float(config.get("bm25_weight", 0.5)),
            dense_weight=float(config.get("dense_weight", 0.5)),
        )
    else:
        raise RetrieverError("Corrective RAG retriever must be one of: bm25, dense, hybrid.")

    annotated = []
    for doc in docs:
        row = doc.copy()
        row["corrective_stage"] = stage
        row["correction_round"] = round_index
        row["corrective_retriever"] = retrieval_backend
        annotated.append(row)
    return annotated


def load_corrective_dense_retriever(config: dict[str, Any]) -> Any:
    """Load the dense retriever needed by dense or hybrid corrective retrieval."""
    dense_index_path = config.get("dense_index_path")
    dense_metadata_path = config.get("dense_metadata_path")
    if not dense_index_path:
        raise RetrieverError("Corrective RAG with dense requires config['dense_index_path'].")
    if not dense_metadata_path:
        raise RetrieverError(
            "Corrective RAG with dense requires config['dense_metadata_path']."
        )
    return load_dense_retriever(Path(dense_index_path), Path(dense_metadata_path))


def build_corrected_query(
    question: str,
    current_query: str,
    retrieved_docs: list[dict[str, Any]],
    correction_mode: str,
    config: dict[str, Any],
    generator: BaseGenerator | None,
) -> str:
    """Create the next retrieval query for a corrective round."""
    if correction_mode == "rewrite_query":
        if generator is not None:
            try:
                return generator.generate(build_rewrite_prompt(question, current_query, retrieved_docs)).strip()
            except Exception:  # noqa: BLE001 - use deterministic fallback.
                pass
        return rule_based_rewrite(question)
    if correction_mode == "expand_query":
        return expanded_query(question, retrieved_docs)
    if correction_mode == "fallback_hybrid":
        return expanded_query(question, retrieved_docs)
    if correction_mode == "abstain_if_insufficient":
        return current_query
    raise RetrieverError(
        "correction_mode must be one of: rewrite_query, expand_query, "
        "fallback_hybrid, abstain_if_insufficient."
    )


def corrected_retrieval_backend(initial_backend: str, correction_mode: str) -> str:
    """Return the retrieval backend to use after a correction."""
    if correction_mode == "fallback_hybrid":
        return "hybrid"
    return initial_backend


def build_rewrite_prompt(
    question: str,
    current_query: str,
    retrieved_docs: list[dict[str, Any]],
) -> str:
    """Build a generator prompt for query rewriting."""
    context = "\n".join(str(doc.get("text", ""))[:400] for doc in retrieved_docs[:3])
    return (
        "Rewrite the retrieval query to find better evidence for the question. "
        "Return only the rewritten search query.\n\n"
        f"Question: {question}\n"
        f"Current query: {current_query}\n\n"
        f"Current evidence snippets:\n{context or 'No evidence.'}\n\n"
        "Rewritten query:"
    )


def rule_based_rewrite(question: str) -> str:
    """Create a simple retrieval-oriented rewrite from question keywords."""
    terms = sorted(keyword_terms(question))
    return " ".join(terms) if terms else question


def expanded_query(question: str, retrieved_docs: list[dict[str, Any]]) -> str:
    """Expand a query with high-frequency evidence terms."""
    counts: dict[str, int] = {}
    for term in keyword_terms(question):
        counts[term] = counts.get(term, 0) + 3
    for doc in retrieved_docs:
        for term in keyword_terms(str(doc.get("title", "")) + " " + str(doc.get("text", ""))):
            counts[term] = counts.get(term, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    additions = [term for term, _ in ranked[:10] if term not in keyword_terms(question)]
    return " ".join([question, *additions]).strip()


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


def make_openrouter_generator(config: dict[str, Any]) -> BaseGenerator:
    """Build a real generator from technique config."""
    return make_configured_generator(config)


def clamp_int(value: Any, minimum: int, maximum: int) -> int:
    """Clamp an integer setting."""
    return max(minimum, min(maximum, int(value)))
