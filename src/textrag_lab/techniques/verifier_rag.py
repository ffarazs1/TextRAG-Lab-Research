"""Verifier-guided RAG with post-generation answer support checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.evaluation.answer_verification import verify_answer_support
from textrag_lab.generation.base import BaseGenerator
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.reranking.cross_encoder_reranker import (
    DEFAULT_RERANKER_MODEL,
    CrossEncoderReranker,
)
from textrag_lab.retrieval.bm25_retriever import RetrieverError, load_bm25_retriever
from textrag_lab.retrieval.dense_retriever import load_dense_retriever
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt
from textrag_lab.techniques.hybrid_rag import merge_results
from textrag_lab.techniques.rerank_rag import retrieve_candidates


ABSTENTION_ANSWER = "Insufficient verified evidence in the retrieved context to answer reliably."
MOCK_ANSWER = "Mock answer using verifier-guided retrieved evidence"
UNCERTAINTY_PREFIX = "Verification warning: retrieved evidence may not fully support this answer. "


class VerifierRAGTechnique(BaseTechnique):
    """Generate an answer, verify support, then revise, warn, or abstain."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run Verifier-guided RAG for one question."""
        retrieval_backend = str(config.get("retrieval_backend") or config.get("retriever_type", "bm25"))
        verifier_mode = str(config.get("verifier_mode", "lexical_overlap"))
        verification_threshold = float(config.get("verification_threshold", 0.25))
        max_revision_rounds = clamp_int(config.get("max_revision_rounds", 1), 0, 3)
        failure_action = str(config.get("verification_failure_action", "revise_answer"))
        top_k = max(1, int(config.get("top_k", 5)))
        candidate_count = max(int(config.get("candidate_count", 20)), top_k)
        generator_name = str(config.get("generator", "mock"))
        generator = make_openrouter_generator(config) if is_real_generator_mode(generator_name) else None

        retrieved_docs = retrieve_verifier_docs(question, config, retrieval_backend, top_k, candidate_count)
        citations = [doc["chunk_id"] for doc in retrieved_docs]
        initial_answer = generate_answer(question, retrieved_docs, config, generator)
        initial_verification = verify_answer_support(
            question,
            initial_answer,
            retrieved_docs,
            citations,
            verifier_mode,
            verification_threshold,
            generator=generator,
        )

        final_answer = initial_answer
        final_verification = initial_verification
        revised_answer = ""
        revision_rounds_used = 0
        warning_added = False
        abstained = False

        if not bool(initial_verification["passed"]):
            if failure_action == "revise_answer":
                for _ in range(max_revision_rounds):
                    revision_rounds_used += 1
                    revised_answer = revise_answer(question, final_answer, retrieved_docs, config, generator)
                    final_answer = revised_answer
                    final_verification = verify_answer_support(
                        question,
                        final_answer,
                        retrieved_docs,
                        citations,
                        verifier_mode,
                        verification_threshold,
                        generator=generator,
                    )
                    if bool(final_verification["passed"]):
                        break
                if not bool(final_verification["passed"]):
                    final_answer = UNCERTAINTY_PREFIX + final_answer
                    warning_added = True
            elif failure_action == "add_uncertainty_warning":
                final_answer = UNCERTAINTY_PREFIX + final_answer
                warning_added = True
            elif failure_action == "keep_with_warning":
                warning_added = True
            elif failure_action == "abstain":
                final_answer = ABSTENTION_ANSWER
                abstained = True
            else:
                raise RetrieverError(
                    "verification_failure_action must be one of: revise_answer, "
                    "add_uncertainty_warning, abstain, keep_with_warning."
                )

        metadata = {
            "technique": "Verifier-guided RAG",
            "question": question,
            "generator": generator_name,
            "model": config.get("model"),
            "retrieval_backend": retrieval_backend,
            "retriever_type": retrieval_backend,
            "verifier_mode": verifier_mode,
            "verification_threshold": verification_threshold,
            "verification_failure_action": failure_action,
            "max_revision_rounds": max_revision_rounds,
            "candidate_count": candidate_count,
            "initial_answer": initial_answer,
            "revised_answer": revised_answer,
            "final_answer": final_answer,
            "verification_passed_initially": bool(initial_verification["passed"]),
            "verification_passed_finally": bool(final_verification["passed"]),
            "initial_verification_score": float(initial_verification["score"]),
            "final_verification_score": float(final_verification["score"]),
            "revision_rounds_used": revision_rounds_used,
            "verifier_reason": final_verification["reason"],
            "initial_verifier_reason": initial_verification["reason"],
            "abstained": abstained,
            "warning_added": warning_added,
            "supported_claim_count": int(final_verification.get("supported_claim_count", 0)),
            "unsupported_claim_count": int(final_verification.get("unsupported_claim_count", 0)),
            "retrieved_chunks": retrieved_docs,
        }
        return make_result(
            answer=final_answer,
            retrieved_docs=retrieved_docs,
            citations=citations,
            metadata=metadata,
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Verifier-guided RAG for one query."""
    return VerifierRAGTechnique().run_query(question, config)


def retrieve_verifier_docs(
    question: str,
    config: dict[str, Any],
    retrieval_backend: str,
    top_k: int,
    candidate_count: int,
) -> list[dict[str, Any]]:
    """Retrieve evidence using BM25, dense, hybrid, or rerank backend."""
    if retrieval_backend == "bm25":
        docs = load_bm25_retriever(Path(config["index_path"])).search(question, top_k)
    elif retrieval_backend == "dense":
        docs = load_verifier_dense_retriever(config).search(question, top_k)
    elif retrieval_backend == "hybrid":
        bm25_docs = load_bm25_retriever(Path(config["index_path"])).search(question, top_k)
        dense_docs = load_verifier_dense_retriever(config).search(question, top_k)
        docs = merge_results(
            bm25_docs,
            dense_docs,
            top_k,
            bm25_weight=float(config.get("bm25_weight", 0.5)),
            dense_weight=float(config.get("dense_weight", 0.5)),
        )
    elif retrieval_backend == "rerank":
        candidate_source = str(config.get("rerank_candidate_source", "bm25"))
        candidates = retrieve_candidates(question, config, candidate_count, candidate_source)
        reranker = CrossEncoderReranker(str(config.get("reranker") or DEFAULT_RERANKER_MODEL))
        docs = reranker.rerank(question, candidates, top_k)
    else:
        raise RetrieverError("Verifier-guided RAG retriever must be one of: bm25, dense, hybrid, rerank.")

    annotated = []
    for doc in docs:
        row = doc.copy()
        row["verifier_retriever"] = retrieval_backend
        annotated.append(row)
    return annotated


def load_verifier_dense_retriever(config: dict[str, Any]) -> Any:
    """Load dense retriever for dense or hybrid verifier retrieval."""
    return load_dense_retriever(
        Path(config["dense_index_path"]),
        Path(config["dense_metadata_path"]),
    )


def generate_answer(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    config: dict[str, Any],
    generator: BaseGenerator | None,
) -> str:
    """Generate the initial answer or return a deterministic mock answer."""
    if generator is None:
        return MOCK_ANSWER
    return generator.generate(build_answer_prompt(question, retrieved_docs, config))


def revise_answer(
    question: str,
    answer: str,
    retrieved_docs: list[dict[str, Any]],
    config: dict[str, Any],
    generator: BaseGenerator | None,
) -> str:
    """Revise an unsupported answer using only retrieved evidence."""
    if generator is None:
        return answer + " " + supported_terms_from_docs(retrieved_docs)
    return generator.generate(build_revision_prompt(question, answer, retrieved_docs, config))


def build_revision_prompt(
    question: str,
    answer: str,
    retrieved_docs: list[dict[str, Any]],
    config: dict[str, Any],
) -> str:
    """Build a prompt for answer revision after verifier failure."""
    context = "\n\n".join(
        f"[{doc.get('chunk_id', '')}] {doc.get('title', '')}\n{doc.get('text', '')}"
        for doc in retrieved_docs
    )
    return (
        "Revise the answer so every claim is supported by the retrieved evidence. "
        "If the evidence is insufficient, say so. Keep the answer concise.\n\n"
        f"Question: {question}\n\n"
        f"Current answer: {answer}\n\n"
        f"Evidence:\n{context or 'No retrieved evidence.'}\n\n"
        "Revised answer:"
    )


def supported_terms_from_docs(retrieved_docs: list[dict[str, Any]]) -> str:
    """Return a short evidence-derived suffix for mock revision tests."""
    terms: list[str] = []
    for doc in retrieved_docs[:2]:
        for token in str(doc.get("text", "")).split()[:8]:
            cleaned = token.strip(".,;:()[]").lower()
            if cleaned and cleaned not in terms:
                terms.append(cleaned)
    return " ".join(terms[:12])


def make_openrouter_generator(config: dict[str, Any]) -> BaseGenerator:
    """Build the configured real generator backend."""
    return make_configured_generator(config)


def clamp_int(value: Any, minimum: int, maximum: int) -> int:
    """Clamp an integer setting."""
    return max(minimum, min(maximum, int(value)))
