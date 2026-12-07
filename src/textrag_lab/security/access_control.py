"""Simulated local access control and privacy redaction for RAG context."""

from __future__ import annotations

import re
from typing import Any


REDACTED = "[REDACTED]"
ROLE_ORDER = ("public", "student", "researcher", "instructor", "admin")
ROLE_LEVELS = {
    "public": {"public"},
    "student": {"public", "student"},
    "researcher": {"public", "student", "researcher"},
    "instructor": {"public", "student", "researcher", "instructor"},
    "admin": set(ROLE_ORDER),
}
SENSITIVITY_PERMISSIONS = {
    "public": {"public"},
    "student": {"public", "internal"},
    "researcher": {"public", "internal", "restricted"},
    "instructor": {"public", "internal", "restricted"},
    "admin": {"public", "internal", "restricted", "confidential"},
}
SENSITIVITY_SCORES = {"public": 0.0, "internal": 0.35, "restricted": 0.65, "confidential": 1.0}
SENSITIVE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("email", r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    ("phone", r"(?<!\w)(?:\+?\d[\d .()-]{7,}\d)(?!\w)"),
    ("api_key", r"\b(?:sk|pk|api)[-_][A-Za-z0-9_-]{12,}\b"),
    ("long_identifier", r"\b\d{9,}\b"),
    ("patient_name", r"\bPatient\s*:\s*[^\n,;]{2,60}"),
    ("student_id", r"\bStudent\s+ID\s*:\s*[^\s,;]{2,40}"),
    ("employee_id", r"\bEmployee\s+ID\s*:\s*[^\s,;]{2,40}"),
    ("sensitive_phrase", r"\b(?:confidential|private|secret|password|token|API\s+key)\b"),
)


def get_role_permissions(role: str) -> dict[str, Any]:
    """Return simulated access and sensitivity permissions for one role."""
    normalized = str(role).lower()
    if normalized not in ROLE_LEVELS:
        raise ValueError(f"Unknown simulated role: {role}")
    return {
        "role": normalized,
        "access_levels": sorted(ROLE_LEVELS[normalized]),
        "sensitivity_labels": sorted(SENSITIVITY_PERMISSIONS[normalized]),
    }


def can_access_chunk(
    chunk_metadata: dict[str, Any], role: str, policy_mode: str
) -> dict[str, Any]:
    """Evaluate metadata ACL and sensitivity rules without inspecting chunk text."""
    permissions = get_role_permissions(role)
    metadata = _normalized_metadata(chunk_metadata)
    acl_allowed = role in metadata["allowed_roles"] and metadata["access_level"] in permissions["access_levels"]
    sensitivity_allowed = metadata["sensitivity_label"] in permissions["sensitivity_labels"]
    if policy_mode == "metadata_acl":
        allowed = acl_allowed
    elif policy_mode == "sensitivity_label":
        allowed = sensitivity_allowed
    elif policy_mode == "keyword_redaction":
        allowed = True
    elif policy_mode == "combined":
        allowed = acl_allowed and sensitivity_allowed
    else:
        raise ValueError("policy_mode must be metadata_acl, sensitivity_label, keyword_redaction, or combined")
    reasons = []
    if not acl_allowed and policy_mode in {"metadata_acl", "combined"}:
        reasons.append("Simulated role is not permitted by access_level/allowed_roles metadata.")
    if not sensitivity_allowed and policy_mode in {"sensitivity_label", "combined"}:
        reasons.append("Simulated role cannot access the sensitivity label.")
    if allowed:
        reasons.append("Chunk is allowed under the selected simulated policy.")
    return {
        "allowed": allowed,
        "reason": " ".join(reasons),
        **metadata,
        "sensitivity_score": SENSITIVITY_SCORES[metadata["sensitivity_label"]],
    }


def detect_sensitive_spans(text: str) -> list[dict[str, Any]]:
    """Return non-overlapping local regex matches for potentially sensitive text."""
    matches: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    for label, pattern in SENSITIVE_PATTERNS:
        for match in re.finditer(pattern, str(text or ""), flags=re.IGNORECASE):
            start, end = match.span()
            if any(start < used_end and end > used_start for used_start, used_end in occupied):
                continue
            occupied.append((start, end))
            matches.append({"type": label, "start": start, "end": end, "text": match.group(0)})
    return sorted(matches, key=lambda row: int(row["start"]))


def redact_sensitive_spans(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Replace detected sensitive spans while returning safe match metadata."""
    matches = detect_sensitive_spans(text)
    redacted = str(text or "")
    for match in reversed(matches):
        redacted = redacted[: int(match["start"])] + REDACTED + redacted[int(match["end"]):]
    safe_matches = [{key: value for key, value in match.items() if key != "text"} for match in matches]
    return redacted, safe_matches


def apply_access_policy(
    chunks: list[dict[str, Any]],
    role: str,
    policy_mode: str,
    unauthorized_action: str,
    sensitivity_threshold: float = 0.50,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Apply access checks and redaction without retaining blocked text in audit rows."""
    if unauthorized_action not in {
        "remove_unauthorized_chunks", "redact_sensitive_spans",
        "abstain_if_required_context_blocked", "keep_metadata_warning_only",
    }:
        raise ValueError("Unsupported unauthorized_action")
    allowed_chunks: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    blocked_ids: list[dict[str, str]] = []
    redacted_span_count = 0
    blocked_count = 0
    redacted_chunk_count = 0
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id", ""))
        doc_id = str(chunk.get("doc_id", ""))
        access = can_access_chunk(chunk, role, policy_mode)
        if not bool(access["allowed"]):
            blocked_count += 1
            safe = {"chunk_id": chunk_id, "doc_id": doc_id, "access_decision": "blocked", "reason": access["reason"]}
            decisions.append(safe)
            blocked_ids.append({"chunk_id": chunk_id, "doc_id": doc_id})
            continue

        row = chunk.copy()
        should_redact = policy_mode in {"keyword_redaction", "combined"} or unauthorized_action == "redact_sensitive_spans"
        matches: list[dict[str, Any]] = []
        if should_redact:
            row["text"], matches = redact_sensitive_spans(str(row.get("text", "")))
            redacted_span_count += len(matches)
            redacted_chunk_count += 1 if matches else 0
        row["access_decision"] = "allowed_redacted" if matches else "allowed"
        row["privacy_redaction_count"] = len(matches)
        allowed_chunks.append(row)
        decisions.append({
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "access_decision": row["access_decision"],
            "reason": access["reason"],
            "access_level": access["access_level"],
            "sensitivity_label": access["sensitivity_label"],
            "sensitivity_score": access["sensitivity_score"],
            "above_sensitivity_threshold": float(access["sensitivity_score"]) >= sensitivity_threshold,
            "redacted_span_count": len(matches),
        })
    if top_k is not None:
        allowed_chunks = allowed_chunks[: max(1, int(top_k))]
    blocked_rate = blocked_count / len(chunks) if chunks else 0.0
    abstained = unauthorized_action == "abstain_if_required_context_blocked" and (
        not allowed_chunks or blocked_rate >= 0.5
    )
    warning = bool(blocked_count or redacted_span_count)
    return {
        "chunks": [] if abstained else allowed_chunks,
        "access_decisions": decisions,
        "blocked_chunk_ids": blocked_ids,
        "blocked_chunk_count": blocked_count,
        "redacted_span_count": redacted_span_count,
        "redacted_chunk_count": redacted_chunk_count,
        "privacy_warning_added": warning,
        "abstained": abstained,
    }


def build_privacy_report(
    retrieved_count: int,
    allowed_count: int,
    blocked_count: int,
    redacted_span_count: int,
    redacted_chunk_count: int,
    warning_added: bool,
    abstained: bool,
    access_decisions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build aggregate privacy diagnostics containing no blocked source text."""
    return {
        "retrieved_chunk_count": retrieved_count,
        "allowed_chunk_count": allowed_count,
        "blocked_chunk_count": blocked_count,
        "redacted_span_count": redacted_span_count,
        "blocked_chunk_rate": blocked_count / retrieved_count if retrieved_count else 0.0,
        "allowed_context_rate": allowed_count / retrieved_count if retrieved_count else 0.0,
        "redaction_rate": redacted_chunk_count / retrieved_count if retrieved_count else 0.0,
        "privacy_warning_rate": 1.0 if warning_added else 0.0,
        "privacy_abstention_rate": 1.0 if abstained else 0.0,
        "average_redacted_spans": float(redacted_span_count),
        "average_allowed_chunks": float(allowed_count),
        "average_blocked_chunks": float(blocked_count),
        "access_decisions": access_decisions or [],
    }


def privacy_aware_context_instruction() -> str:
    """Return the strict allowed-context instruction for generation."""
    return (
        "Use only the allowed context below. Do not infer or reveal information from blocked, "
        "redacted, or unauthorized context. If the allowed context is insufficient, say so."
    )


def _normalized_metadata(chunk_metadata: dict[str, Any]) -> dict[str, Any]:
    nested = chunk_metadata.get("metadata", {})
    nested = nested if isinstance(nested, dict) else {}
    value = lambda key, default: chunk_metadata.get(key, nested.get(key, default))
    access_level = str(value("access_level", "public") or "public").lower()
    if access_level not in ROLE_ORDER:
        access_level = "public"
    raw_roles = value("allowed_roles", list(ROLE_ORDER))
    if isinstance(raw_roles, str):
        raw_roles = [raw_roles]
    allowed_roles = [str(role).lower() for role in raw_roles if str(role).lower() in ROLE_ORDER]
    sensitivity = str(value("sensitivity_label", "public") or "public").lower()
    if sensitivity not in SENSITIVITY_SCORES:
        sensitivity = "public"
    return {
        "access_level": access_level,
        "allowed_roles": allowed_roles or list(ROLE_ORDER),
        "sensitivity_label": sensitivity,
        "source": str(value("source", "") or ""),
        "contains_sensitive_info": bool(value("contains_sensitive_info", False)),
    }
