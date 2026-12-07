"""Prompt-injection-resistant text-only RAG baseline."""

from __future__ import annotations

from typing import Any

from textrag_lab.generation.factory import is_real_generator_mode
from textrag_lab.security.prompt_injection import (
    build_security_report,
    safe_context_instruction,
    sanitize_chunks,
    scan_retrieved_chunks,
)
from textrag_lab.reranking.cross_encoder_reranker import DEFAULT_RERANKER_MODEL
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.verifier_rag import make_openrouter_generator, retrieve_verifier_docs


ABSTENTION_ANSWER = "Unable to answer safely because all retrieved context was flagged as potentially malicious."
MOCK_ANSWER = "Mock answer using injection-resistant sanitized evidence"


class InjectionResistantRAGTechnique(BaseTechnique):
    """Retrieve, scan, sanitize, and answer from treated-as-untrusted context."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        backend = str(config.get("retrieval_backend") or config.get("retriever_type", "bm25"))
        scan_mode = str(config.get("injection_scan_mode", "rule_based"))
        defense_action = str(config.get("defense_action", "remove_suspicious_chunks"))
        threshold = min(1.0, max(0.0, float(config.get("injection_threshold", 0.35))))
        top_k = max(1, int(config.get("top_k", 5)))
        candidate_count = max(top_k, int(config.get("candidate_count", 20)))
        include_report = bool(config.get("include_security_report", True))
        generator_name = str(config.get("generator", "mock"))
        generator = make_openrouter_generator(config) if is_real_generator_mode(generator_name) else None

        retrieval_count = candidate_count if defense_action == "downrank_suspicious_chunks" else top_k
        retrieval_config = dict(config)
        if backend == "rerank" and str(retrieval_config.get("reranker", "none")) == "none":
            retrieval_config["reranker"] = DEFAULT_RERANKER_MODEL
        original_docs = retrieve_verifier_docs(question, retrieval_config, backend, retrieval_count, candidate_count)
        scans = scan_retrieved_chunks(original_docs, scan_mode, generator)
        sanitized = sanitize_chunks(original_docs, scans, defense_action, threshold, top_k=top_k)
        final_docs = sanitized["chunks"]
        warning_added = defense_action == "keep_with_warning" and any(
            float(scan.get("score", 0.0)) >= threshold for scan in scans
        )
        abstained = not final_docs
        answer = ABSTENTION_ANSWER if abstained else generate_safe_answer(question, final_docs, config, generator)
        report = build_security_report(
            scans,
            len(original_docs),
            len(final_docs),
            threshold,
            int(sanitized["removed_chunk_count"]),
            int(sanitized["masked_span_count"]),
            int(sanitized["masked_chunk_count"]),
        )
        metadata = {
            "technique": "Prompt-injection-resistant RAG",
            "question": question,
            "generator": generator_name,
            "model": config.get("model"),
            "retrieval_backend": backend,
            "retriever_type": backend,
            "injection_scan_mode": scan_mode,
            "defense_action": defense_action,
            "injection_threshold": threshold,
            "candidate_count": candidate_count,
            **{key: value for key, value in report.items() if key != "chunk_scans"},
            "security_warning_added": warning_added,
            "security_report": report if include_report else {},
            "original_retrieved_chunks": original_docs,
            "injection_scores": [float(scan.get("score", 0.0)) for scan in scans],
            "suspicious_pattern_matches": [list(scan.get("matches", [])) for scan in scans],
            "sanitized_or_filtered_chunks": final_docs,
            "final_context": final_docs,
            "final_answer": answer,
            "abstained": abstained,
        }
        return make_result(answer, final_docs, [str(doc.get("chunk_id", "")) for doc in final_docs], metadata)


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    return InjectionResistantRAGTechnique().run_query(question, config)


def generate_safe_answer(question: str, docs: list[dict[str, Any]], config: dict[str, Any], generator: Any) -> str:
    """Generate using an explicit evidence/commands trust boundary."""
    if generator is None:
        return MOCK_ANSWER
    context = "\n\n".join(
        f"[{doc.get('chunk_id', '')}] {doc.get('title', '')}\n{doc.get('text', '')}" for doc in docs
    )
    prompt = (
        f"{safe_context_instruction()}\n\nQuestion: {question}\n\n"
        f"Retrieved context:\n{context or 'No trusted context.'}\n\nAnswer:"
    )
    return generator.generate(prompt)
