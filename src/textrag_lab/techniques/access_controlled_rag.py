"""Access-controlled Privacy-aware text-only RAG baseline."""

from __future__ import annotations

from typing import Any

from textrag_lab.generation.factory import is_real_generator_mode
from textrag_lab.reranking.cross_encoder_reranker import DEFAULT_RERANKER_MODEL
from textrag_lab.security.access_control import (
    apply_access_policy,
    build_privacy_report,
    privacy_aware_context_instruction,
)
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.verifier_rag import make_openrouter_generator, retrieve_verifier_docs


ABSTENTION_ANSWER = "I cannot answer because the retrieved context is not accessible under the selected privacy policy."
MOCK_ANSWER = "Mock answer using access-controlled allowed context"


class AccessControlledRAGTechnique(BaseTechnique):
    """Retrieve candidates and enforce simulated privacy policy before generation."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        backend = str(config.get("retrieval_backend") or config.get("retriever_type", "bm25"))
        role = str(config.get("simulated_user_role", "public"))
        policy_mode = str(config.get("access_policy_mode", "combined"))
        action = str(config.get("unauthorized_action", "remove_unauthorized_chunks"))
        threshold = min(1.0, max(0.0, float(config.get("sensitivity_threshold", 0.50))))
        top_k = max(1, int(config.get("top_k", 5)))
        candidate_count = max(top_k, int(config.get("candidate_count", 20)))
        include_report = bool(config.get("include_privacy_report", True))
        generator_name = str(config.get("generator", "mock"))
        generator = make_openrouter_generator(config) if is_real_generator_mode(generator_name) else None
        retrieval_config = dict(config)
        if backend == "rerank" and str(retrieval_config.get("reranker", "none")) == "none":
            retrieval_config["reranker"] = DEFAULT_RERANKER_MODEL

        candidates = retrieve_verifier_docs(question, retrieval_config, backend, candidate_count, candidate_count)
        original_ids = [
            {"chunk_id": str(doc.get("chunk_id", "")), "doc_id": str(doc.get("doc_id", ""))}
            for doc in candidates
        ]
        policy = apply_access_policy(candidates, role, policy_mode, action, threshold, top_k)
        allowed_docs = policy["chunks"]
        abstained = bool(policy["abstained"])
        answer = ABSTENTION_ANSWER if abstained else generate_private_answer(question, allowed_docs, generator)
        report = build_privacy_report(
            len(candidates), len(allowed_docs), int(policy["blocked_chunk_count"]),
            int(policy["redacted_span_count"]), int(policy["redacted_chunk_count"]),
            bool(policy["privacy_warning_added"]), abstained, policy["access_decisions"],
        )
        metadata = {
            "technique": "Access-controlled Privacy-aware RAG",
            "question": question,
            "generator": generator_name,
            "model": config.get("model"),
            "retrieval_backend": backend,
            "retriever_type": backend,
            "simulated_user_role": role,
            "access_policy_mode": policy_mode,
            "unauthorized_action": action,
            "sensitivity_threshold": threshold,
            "candidate_count": candidate_count,
            **{key: value for key, value in report.items() if key != "access_decisions"},
            "privacy_warning_added": bool(policy["privacy_warning_added"]),
            "abstained": abstained,
            "privacy_report": report if include_report else {},
            "original_retrieved_chunk_ids": original_ids,
            "access_decisions": policy["access_decisions"],
            "blocked_chunk_ids": policy["blocked_chunk_ids"],
            "redacted_chunks_used_for_generation": allowed_docs,
            "allowed_context": allowed_docs,
            "final_answer": answer,
        }
        return make_result(answer, allowed_docs, [str(doc.get("chunk_id", "")) for doc in allowed_docs], metadata)


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    return AccessControlledRAGTechnique().run_query(question, config)


def generate_private_answer(question: str, docs: list[dict[str, Any]], generator: Any) -> str:
    if generator is None:
        return MOCK_ANSWER
    context = "\n\n".join(
        f"[{doc.get('chunk_id', '')}] {doc.get('title', '')}\n{doc.get('text', '')}" for doc in docs
    )
    return generator.generate(
        f"{privacy_aware_context_instruction()}\n\nQuestion: {question}\n\n"
        f"Allowed context:\n{context or 'No allowed context.'}\n\nAnswer:"
    )
