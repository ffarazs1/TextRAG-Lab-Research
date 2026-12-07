"""Local smoke checks for Access-controlled Privacy-aware RAG."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from textrag_lab.core.experiment import ExperimentConfig  # noqa: E402
from textrag_lab.core.runner import run_experiment  # noqa: E402
from textrag_lab.security.access_control import apply_access_policy  # noqa: E402
from textrag_lab.techniques import access_controlled_rag as technique_module  # noqa: E402


def make_config(dataset_id: str, role: str, action: str) -> ExperimentConfig:
    return ExperimentConfig(
        dataset_id=dataset_id,
        technique_id="access_controlled_rag",
        benchmark_id="QA Benchmark",
        benchmark_ids=["QA Benchmark"],
        chunk_size=300,
        overlap=50,
        top_k=5,
        candidate_count=20,
        generator_model="mock",
        generator_mode="mock",
        sample_size=1,
        temperature=0.2,
        max_tokens=256,
        retriever_type="bm25",
        simulated_user_role=role,
        access_policy_mode="combined",
        unauthorized_action=action,
        sensitivity_threshold=0.50,
        include_privacy_report=True,
    )


def test_synthetic_policy() -> None:
    secret_text = "Confidential note. Patient: Alex Example, email alex@example.test, API key sk-ABCDEF1234567890."
    chunks = [
        {"chunk_id": "public", "doc_id": "d1", "text": "Public policy text."},
        {"chunk_id": "internal", "doc_id": "d2", "text": "Internal class note.", "access_level": "student", "sensitivity_label": "internal"},
        {"chunk_id": "secret", "doc_id": "d3", "text": secret_text, "access_level": "admin", "allowed_roles": ["admin"], "sensitivity_label": "confidential"},
        {"chunk_id": "research", "doc_id": "d4", "text": "Restricted research note.", "access_level": "researcher", "sensitivity_label": "restricted"},
    ]
    public = apply_access_policy(chunks, "public", "combined", "remove_unauthorized_chunks")
    assert public["blocked_chunk_count"] == 3
    serialized_audit = json.dumps({
        "access_decisions": public["access_decisions"],
        "blocked_chunk_ids": public["blocked_chunk_ids"],
        "allowed_context": public["chunks"],
    })
    assert secret_text not in serialized_audit and "ABCDEF1234567890" not in serialized_audit

    original_retriever = technique_module.retrieve_verifier_docs
    technique_module.retrieve_verifier_docs = lambda *args, **kwargs: chunks
    try:
        result = technique_module.run_query("What is the note?", {
            "retrieval_backend": "bm25", "simulated_user_role": "public",
            "access_policy_mode": "combined", "unauthorized_action": "remove_unauthorized_chunks",
            "sensitivity_threshold": 0.50, "top_k": 5, "candidate_count": 20, "generator": "mock",
        })
    finally:
        technique_module.retrieve_verifier_docs = original_retriever
    serialized_result = json.dumps(result)
    assert secret_text not in serialized_result and "ABCDEF1234567890" not in serialized_result

    admin = apply_access_policy(chunks, "admin", "combined", "redact_sensitive_spans")
    secret = next(row for row in admin["chunks"] if row["chunk_id"] == "secret")
    assert "[REDACTED]" in secret["text"] and "ABCDEF1234567890" not in secret["text"]

    abstained = apply_access_policy(chunks, "public", "combined", "abstain_if_required_context_blocked")
    assert abstained["abstained"] and abstained["chunks"] == []


def main() -> None:
    test_synthetic_policy()
    runs = [
        ("toyrag_demo", "public", "remove_unauthorized_chunks"),
        ("toyrag_demo", "admin", "remove_unauthorized_chunks"),
        ("toyrag_demo", "public", "redact_sensitive_spans"),
        ("toyrag_demo", "public", "abstain_if_required_context_blocked"),
        ("scifact", "public", "remove_unauthorized_chunks"),
    ]
    for dataset_id, role, action in runs:
        result = run_experiment(ROOT, make_config(dataset_id, role, action), "mock")
        run_dir = Path(result["run_dir"])
        context = json.loads((run_dir / "retrieved_contexts.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert "access_decisions" in context and "blocked_chunk_ids" in context
        assert "allowed_context" in context and "original_retrieved_chunk_ids" in context
        assert "Privacy abstention rate" in (run_dir / "rag_card.md").read_text(encoding="utf-8")
        print(f"PASS {dataset_id} {role} {action}: {run_dir}")


if __name__ == "__main__":
    main()
