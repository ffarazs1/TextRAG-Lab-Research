#!/usr/bin/env python3
"""Audit prepared dataset adapters for benchmark validity risks."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from textrag_lab.content_equivalence import (
    CONTENT_EQUIVALENCE_POLICY,
    content_id_for_text,
    normalize_content_text,
)
from textrag_lab.datasets.status import PROFILE_MODES, get_profile_status, load_dataset_status, processed_paths_for_mode


METADATA_FIELDS = (
    "evaluation_split",
    "corpus_type",
    "source_dataset",
    "source_revision",
    "sampling_method",
    "random_seed",
    "leakage_status",
    "publication_valid",
)
PROVISIONAL_VALIDATION_STATUSES = {"backfilled_unverified"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--datasets", nargs="*", default=["all"])
    parser.add_argument("--modes", nargs="*", default=list(PROFILE_MODES))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-leakage-docs", type=int, default=2000)
    parser.add_argument("--max-leakage-queries", type=int, default=2000)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    dataset_ids = selected_dataset_ids(project_root, args.datasets)
    reports = []
    for dataset_id in dataset_ids:
        for mode in args.modes:
            reports.append(
                audit_dataset_profile(
                    project_root,
                    dataset_id,
                    mode,
                    max_leakage_docs=args.max_leakage_docs,
                    max_leakage_queries=args.max_leakage_queries,
                )
            )

    output_dir = (args.output_dir or project_root / "runs").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dataset_validity_audit.json"
    csv_path = output_dir / "dataset_validity_audit.csv"
    payload = {
        "report_version": 1,
        "dataset_count": len(dataset_ids),
        "profile_count": len(reports),
        "summary": summarize_reports(reports),
        "profiles": reports,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    write_csv(csv_path, reports)

    error_count = sum(len(report["errors"]) for report in reports if report["prepared"])
    warning_count = sum(len(report["warnings"]) for report in reports if report["prepared"])
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    print(f"Prepared profiles audited: {sum(1 for report in reports if report['prepared'])}")
    print(f"Errors: {error_count}; warnings: {warning_count}")
    return 0 if error_count == 0 else 1


def selected_dataset_ids(project_root: Path, requested: list[str]) -> list[str]:
    datasets_dir = project_root / "datasets"
    if requested != ["all"]:
        return sorted(set(requested))
    ids = {path.name for path in datasets_dir.iterdir() if path.is_dir()} if datasets_dir.exists() else set()
    registry_path = project_root / "registry" / "datasets.yaml"
    if registry_path.exists():
        text = registry_path.read_text(encoding="utf-8")
        ids.update(re.findall(r"dataset_id:\s*([A-Za-z0-9_-]+)", text))
    return sorted(ids)


def audit_dataset_profile(
    project_root: Path,
    dataset_id: str,
    mode: str,
    *,
    max_leakage_docs: int = 2000,
    max_leakage_queries: int = 2000,
) -> dict[str, Any]:
    paths = processed_paths_for_mode(project_root / "datasets", dataset_id, mode)
    prepared = all(path.exists() for path in paths.values())
    status_metadata = load_status_metadata(project_root, dataset_id, mode)
    report: dict[str, Any] = {
        "dataset_id": dataset_id,
        "mode": mode,
        "prepared": prepared,
        "paths": {key: str(path) for key, path in paths.items()},
        "metadata": status_metadata,
        "evaluation_split": status_metadata.get("evaluation_split", ""),
        "corpus_type": status_metadata.get("corpus_type", ""),
        "source_dataset": status_metadata.get("source_dataset", ""),
        "source_revision": status_metadata.get("source_revision", ""),
        "sampling_method": status_metadata.get("sampling_method", ""),
        "random_seed": status_metadata.get("random_seed", ""),
        "leakage_status": status_metadata.get("leakage_status", ""),
        "validation_status": status_metadata.get("validation_status", ""),
        "publication_valid": bool(status_metadata.get("publication_valid", False)),
        "errors": [],
        "warnings": [],
        "issues": [],
        "statistics": {},
        "diagnostics": {},
        "counts": {},
        "content_equivalence_policy": CONTENT_EQUIVALENCE_POLICY,
        "audit_limits": {
            "max_leakage_docs": max_leakage_docs,
            "max_leakage_queries": max_leakage_queries,
        },
    }
    if not prepared:
        report["errors"].append("profile_not_prepared")
        report["issues"] = [*report["errors"], *report["warnings"]]
        return report

    corpus = load_jsonl(paths["corpus"])
    queries = load_jsonl(paths["queries"])
    qrels = load_qrels(paths["qrels"])
    report["counts"] = {
        "corpus_rows": len(corpus),
        "query_rows": len(queries),
        "qrels_rows": len(qrels),
    }
    report["content_equivalence_policy"] = CONTENT_EQUIVALENCE_POLICY
    errors = report["errors"]
    warnings = report["warnings"]
    errors.extend(missing_metadata_issues(status_metadata))
    errors.extend(split_mixing_issues(corpus, queries, status_metadata))
    doc_content_ids = {document_id(row): content_id_for_text(document_text(row)) for row in corpus}
    qrels_by_query = qrels_by_query_id(qrels)
    qrel_content_ids_by_query = qrels_by_query_id(qrels, doc_content_ids=doc_content_ids)
    leakage = leakage_issues(
        corpus,
        queries,
        qrels_by_query,
        corpus_type=str(status_metadata.get("corpus_type") or ""),
        max_docs=max_leakage_docs,
        max_queries=max_leakage_queries,
    )
    errors.extend(leakage["errors"])
    warnings.extend(leakage["warnings"])
    report["statistics"].update(leakage.get("statistics", {}))
    report["diagnostics"].update(leakage.get("diagnostics", {}))
    duplicate_report = duplicate_issues(
        corpus,
        queries,
        qrels_by_query,
        qrel_content_ids_by_query=qrel_content_ids_by_query,
        corpus_type=str(status_metadata.get("corpus_type") or ""),
    )
    errors.extend(duplicate_report["errors"])
    warnings.extend(duplicate_report["warnings"])
    report["statistics"].update(duplicate_report.get("statistics", {}))
    report["diagnostics"].update(duplicate_report.get("diagnostics", {}))
    errors.extend(invalid_qrel_issues(corpus, queries, qrels))
    if status_metadata.get("corpus_type") in {"derived", "synthetic"}:
        warnings.append(f"{status_metadata.get('corpus_type')}_corpus_usage")
    if status_metadata.get("validation_status") in PROVISIONAL_VALIDATION_STATUSES:
        warnings.append(f"validation_status:{status_metadata.get('validation_status')}")
    metadata_claims_valid = bool(status_metadata.get("publication_valid", False))
    if metadata_claims_valid and status_metadata.get("validation_status") in PROVISIONAL_VALIDATION_STATUSES:
        errors.append("publication_valid_true_with_unverified_backfill")
    if not metadata_claims_valid:
        warnings.append("publication_valid_false")
    report["publication_valid"] = metadata_claims_valid and not errors
    report["statistics"].setdefault("evaluation_queries_removed_as_exact_equivalents", 0)
    report["diagnostics"].setdefault("removed_exact_equivalent_queries", [])
    report["issues"] = [*errors, *warnings]
    return report


def load_status_metadata(project_root: Path, dataset_id: str, mode: str) -> dict[str, Any]:
    try:
        status = load_dataset_status(project_root / "datasets", dataset_id)
        metadata = get_profile_status(status, mode).get("dataset_validity") or {}
        return metadata if isinstance(metadata, dict) else {}
    except Exception:
        return {}


def missing_metadata_issues(metadata: dict[str, Any]) -> list[str]:
    issues = []
    for field in METADATA_FIELDS:
        if field == "source_revision":
            continue
        if metadata.get(field) in (None, ""):
            issues.append(f"missing_source_metadata:{field}")
    if metadata.get("corpus_type") not in {"official", "derived", "synthetic"}:
        issues.append("invalid_corpus_type")
    return issues


def split_mixing_issues(corpus: list[dict[str, Any]], queries: list[dict[str, Any]], metadata: dict[str, Any]) -> list[str]:
    splits = set()
    for row in [*corpus, *queries]:
        row_metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        split = row_metadata.get("source_split")
        if split:
            splits.add(str(split))
    splits.discard("corpus")
    official_split = str(metadata.get("evaluation_split") or "")
    if len(splits) > 1:
        return [f"split_mixing:{','.join(sorted(splits))}"]
    if splits and official_split and official_split not in splits and official_split != "dataset":
        return [f"split_metadata_mismatch:{official_split}!={','.join(sorted(splits))}"]
    return []


def leakage_issues(
    corpus: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    qrels_by_query: dict[str, set[str]],
    *,
    corpus_type: str,
    max_docs: int = 2000,
    max_queries: int = 2000,
) -> dict[str, Any]:
    """Return leakage errors using bounded exact-substring scans."""
    warnings = []
    selected_corpus = corpus[: max(0, max_docs)]
    selected_queries = queries[: max(0, max_queries)]
    if len(corpus) > len(selected_corpus):
        warnings.append(f"leakage_scan_doc_sampled:{len(selected_corpus)}/{len(corpus)}")
    if len(queries) > len(selected_queries):
        warnings.append(f"leakage_scan_query_sampled:{len(selected_queries)}/{len(queries)}")
    doc_texts = [(document_id(doc), normalize(document_text(doc)), doc) for doc in selected_corpus]
    errors = []
    statistics = {
        "relevant_evidence_answer_overlap": 0,
        "unrelated_official_answer_overlap": 0,
        "relevant_evidence_question_overlap": 0,
    }
    diagnostics: dict[str, Any] = {
        "relevant_evidence_answer_overlap_examples": [],
        "unrelated_official_answer_overlap_examples": [],
        "relevant_evidence_question_overlap_examples": [],
    }
    official = corpus_type == "official"
    for query in selected_queries:
        query_id = query_identifier(query)
        question = normalize(str(query.get("question") or ""))
        answers = [normalize(answer) for answer in answer_texts(query)]
        choices = [normalize(choice) for choice in choice_texts(query)]
        relevant_doc_ids = qrels_by_query.get(query_id, set())
        for doc_id, text, doc in doc_texts:
            is_relevant = doc_id in relevant_doc_ids
            if question and question in text:
                if official and is_relevant:
                    statistics["relevant_evidence_question_overlap"] += 1
                    append_example(diagnostics["relevant_evidence_question_overlap_examples"], query_id, doc_id)
                elif not official:
                    errors.append(f"question_text_leakage:{query_id}->{doc_id}")
            for answer in answers:
                if answer and answer in text:
                    if official:
                        if is_relevant:
                            statistics["relevant_evidence_answer_overlap"] += 1
                            append_example(diagnostics["relevant_evidence_answer_overlap_examples"], query_id, doc_id)
                        else:
                            statistics["unrelated_official_answer_overlap"] += 1
                            append_example(diagnostics["unrelated_official_answer_overlap_examples"], query_id, doc_id)
                    else:
                        errors.append(f"answer_leakage:{query_id}->{doc_id}")
            for choice in choices:
                if choice and choice in text:
                    errors.append(f"choice_text_leakage:{query_id}->{doc_id}")
            if not official and explicit_answer_fields(doc):
                errors.append(f"explicit_answer_field_leakage:{doc_id}")
    if official and statistics["unrelated_official_answer_overlap"]:
        warnings.append(f"unrelated_official_answer_overlap:{statistics['unrelated_official_answer_overlap']}")
    return {
        "errors": sorted(set(errors)),
        "warnings": sorted(set(warnings)),
        "statistics": statistics,
        "diagnostics": diagnostics,
    }


def answer_texts(query: dict[str, Any]) -> list[str]:
    values = []
    for field in ("reference_answer", "answer", "correct_answer"):
        value = query.get(field)
        if isinstance(value, str):
            values.append(value)
    choices = query.get("choices")
    correct = str(query.get("correct_answer") or "")
    if isinstance(choices, dict) and correct in choices:
        values.append(str(choices[correct]))
    return [value for value in values if len(normalize(value)) >= 3]


def choice_texts(query: dict[str, Any]) -> list[str]:
    choices = query.get("choices")
    if not isinstance(choices, dict):
        return []
    return [str(value) for value in choices.values() if len(normalize(str(value))) >= 3]


def invalid_qrel_issues(corpus: list[dict[str, Any]], queries: list[dict[str, Any]], qrels: list[tuple[str, str, int]]) -> list[str]:
    corpus_ids = {document_id(row) for row in corpus}
    query_ids = {query_identifier(row) for row in queries}
    issues = []
    seen = set()
    for query_id, doc_id, relevance in qrels:
        key = (query_id, doc_id)
        if key in seen:
            issues.append(f"duplicate_qrel:{query_id}->{doc_id}")
        seen.add(key)
        if query_id not in query_ids:
            issues.append(f"invalid_qrel_missing_query:{query_id}")
        if doc_id not in corpus_ids:
            issues.append(f"invalid_qrel_missing_doc:{doc_id}")
        if relevance <= 0:
            issues.append(f"invalid_qrel_nonpositive_relevance:{query_id}->{doc_id}")
    return sorted(set(issues))


def duplicate_issues(
    corpus: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    qrels_by_query: dict[str, set[str]],
    *,
    qrel_content_ids_by_query: dict[str, set[str]] | None = None,
    corpus_type: str,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    diagnostics: dict[str, Any] = {}
    statistics: dict[str, int] = {}

    query_ids = [query_identifier(row) for row in queries]
    document_ids = [document_id(row) for row in corpus]
    errors.extend(f"duplicate_query_id:{value}" for value, count in Counter(query_ids).items() if value and count > 1)
    errors.extend(f"duplicate_document_id:{value}" for value, count in Counter(document_ids).items() if value and count > 1)

    qrel_content_ids_by_query = qrel_content_ids_by_query or qrels_by_query
    query_record_groups = grouped_indices(queries, lambda row: complete_query_fingerprint(row, qrels_by_query))
    duplicate_query_records = [group for group in query_record_groups.values() if len(group) > 1]
    for group in duplicate_query_records:
        ids = [query_identifier(queries[index]) for index in group]
        errors.append(f"duplicate_complete_query_record:{','.join(ids[:5])}")
    diagnostics["duplicate_complete_query_record_groups"] = [
        query_group_diagnostic([queries[index] for index in group], qrels_by_query, qrel_content_ids_by_query)
        for group in duplicate_query_records[:20]
    ]
    statistics["duplicate_complete_query_record_groups"] = len(duplicate_query_records)

    query_text_groups = grouped_indices(queries, lambda row: normalize_content_text(str(row.get("question") or "")))
    repeated_query_groups = []
    for key, group in query_text_groups.items():
        if not key or len(group) <= 1:
            continue
        rows = [queries[index] for index in group]
        diagnostic = query_group_diagnostic(rows, qrels_by_query, qrel_content_ids_by_query)
        if diagnostic["full_records_identical"]:
            continue
        repeated_query_groups.append(diagnostic)
        if corpus_type == "official":
            warnings.append(f"repeated_official_question_text:{key[:80]}")
        else:
            warnings.append(f"repeated_question_text:{key[:80]}")
    diagnostics["repeated_query_text_groups"] = repeated_query_groups[:20]
    statistics["repeated_query_text_groups"] = len(repeated_query_groups)
    statistics["repeated_query_text_records"] = sum(group["record_count"] for group in repeated_query_groups)
    statistics["repeated_query_text_groups_answers_differ"] = sum(1 for group in repeated_query_groups if group["answers_differ"])
    statistics["repeated_query_text_groups_relevant_qrels_differ"] = sum(1 for group in repeated_query_groups if group["relevant_qrels_differ"])
    statistics["repeated_query_text_groups_relevant_content_qrels_differ"] = sum(1 for group in repeated_query_groups if group["relevant_content_qrels_differ"])
    statistics["repeated_query_text_groups_metadata_differ"] = sum(1 for group in repeated_query_groups if group["metadata_differ"])

    document_record_groups = grouped_indices(corpus, complete_document_fingerprint)
    duplicate_document_records = [group for group in document_record_groups.values() if len(group) > 1]
    for group in duplicate_document_records:
        ids = [document_id(corpus[index]) for index in group]
        errors.append(f"duplicate_complete_document_record:{','.join(ids[:5])}")
    diagnostics["duplicate_complete_document_record_groups"] = [
        document_group_diagnostic([corpus[index] for index in group])
        for group in duplicate_document_records[:20]
    ]
    statistics["duplicate_complete_document_record_groups"] = len(duplicate_document_records)

    content_groups = grouped_indices(corpus, lambda row: content_id_for_text(document_text(row)))
    repeated_document_groups = []
    for key, group in content_groups.items():
        if not key or len(group) <= 1:
            continue
        rows = [corpus[index] for index in group]
        diagnostic = document_group_diagnostic(rows)
        diagnostic["content_id"] = key
        if diagnostic["full_records_identical"]:
            continue
        repeated_document_groups.append(diagnostic)
        if corpus_type == "official":
            warnings.append(f"repeated_official_document_text:{key}")
        else:
            warnings.append(f"repeated_document_text:{key}")
    diagnostics["repeated_document_text_groups"] = repeated_document_groups[:20]
    statistics["repeated_document_text_groups"] = len(repeated_document_groups)
    statistics["duplicate_content_group_count"] = len(repeated_document_groups)
    statistics["repeated_document_text_records"] = sum(group["record_count"] for group in repeated_document_groups)
    statistics["duplicate_content_record_count"] = statistics["repeated_document_text_records"]
    statistics["repeated_document_text_groups_titles_differ"] = sum(1 for group in repeated_document_groups if group["titles_differ"])
    statistics["repeated_document_text_groups_metadata_differ"] = sum(1 for group in repeated_document_groups if group["metadata_differ"])
    statistics["repeated_question_group_count"] = len(repeated_query_groups)

    return {
        "errors": sorted(set(errors)),
        "warnings": sorted(set(warnings)),
        "statistics": statistics,
        "diagnostics": diagnostics,
    }


def grouped_indices(rows: list[dict[str, Any]], key_fn: Any) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        key = key_fn(row)
        if key:
            groups[str(key)].append(index)
    return groups


def query_identifier(row: dict[str, Any]) -> str:
    return str(row.get("query_id") or row.get("id") or "")


def document_id(row: dict[str, Any]) -> str:
    return str(row.get("id") or row.get("doc_id") or "")


def document_text(row: dict[str, Any]) -> str:
    return str(row.get("text") or "")


def explicit_answer_fields(row: dict[str, Any]) -> list[str]:
    return [field for field in ("reference_answer", "answer", "correct_answer", "answers") if field in row]


def qrels_by_query_id(
    qrels: list[tuple[str, str, int]],
    *,
    doc_content_ids: dict[str, str] | None = None,
) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for query_id, doc_id, relevance in qrels:
        if relevance > 0:
            value = str((doc_content_ids or {}).get(str(doc_id)) or doc_id)
            result[str(query_id)].add(value)
    return result


def complete_query_fingerprint(row: dict[str, Any], qrels_by_query: dict[str, set[str]]) -> str:
    payload = {
        "question": row.get("question"),
        "reference_answer": row.get("reference_answer"),
        "answer": row.get("answer"),
        "correct_answer": row.get("correct_answer"),
        "choices": row.get("choices"),
        "metadata": row.get("metadata") if isinstance(row.get("metadata"), dict) else {},
        "qrels": sorted(qrels_by_query.get(query_identifier(row), set())),
    }
    return canonical_json(payload)


def complete_document_fingerprint(row: dict[str, Any]) -> str:
    payload = {
        "title": row.get("title"),
        "text": row.get("text"),
        "metadata": row.get("metadata") if isinstance(row.get("metadata"), dict) else {},
    }
    return canonical_json(payload)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def query_group_diagnostic(
    rows: list[dict[str, Any]],
    qrels_by_query: dict[str, set[str]],
    qrel_content_ids_by_query: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    answers = [canonical_json(answer_payload(row)) for row in rows]
    metadata = [canonical_json(row.get("metadata") if isinstance(row.get("metadata"), dict) else {}) for row in rows]
    qrels = [canonical_json(sorted(qrels_by_query.get(query_identifier(row), set()))) for row in rows]
    qrel_content_ids_by_query = qrel_content_ids_by_query or qrels_by_query
    qrel_content_ids = [
        canonical_json(sorted(qrel_content_ids_by_query.get(query_identifier(row), set())))
        for row in rows
    ]
    full = [complete_query_fingerprint(row, qrels_by_query) for row in rows]
    return {
        "record_count": len(rows),
        "record_ids": [query_identifier(row) for row in rows][:20],
        "answers_differ": len(set(answers)) > 1,
        "relevant_qrels_differ": len(set(qrels)) > 1,
        "relevant_content_qrels_differ": len(set(qrel_content_ids)) > 1,
        "metadata_differ": len(set(metadata)) > 1,
        "titles_differ": False,
        "full_records_identical": len(set(full)) == 1,
    }


def document_group_diagnostic(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metadata = [canonical_json(row.get("metadata") if isinstance(row.get("metadata"), dict) else {}) for row in rows]
    titles = [str(row.get("title") or "") for row in rows]
    full = [complete_document_fingerprint(row) for row in rows]
    return {
        "record_count": len(rows),
        "record_ids": [document_id(row) for row in rows][:20],
        "answers_differ": False,
        "relevant_qrels_differ": False,
        "relevant_content_qrels_differ": False,
        "metadata_differ": len(set(metadata)) > 1,
        "titles_differ": len(set(titles)) > 1,
        "full_records_identical": len(set(full)) == 1,
    }


def answer_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "reference_answer": row.get("reference_answer"),
        "answer": row.get("answer"),
        "correct_answer": row.get("correct_answer"),
        "choices": row.get("choices"),
    }


def append_example(examples: list[dict[str, str]], query_id: str, doc_id: str, *, limit: int = 20) -> None:
    if len(examples) < limit:
        examples.append({"query_id": query_id, "doc_id": doc_id})


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_qrels(path: Path) -> list[tuple[str, str, int]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        return [(str(row.get("query_id") or ""), str(row.get("doc_id") or ""), int(row.get("relevance") or 0)) for row in reader]


def summarize_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    issue_counts: dict[str, int] = defaultdict(int)
    error_counts: dict[str, int] = defaultdict(int)
    warning_counts: dict[str, int] = defaultdict(int)
    for report in reports:
        for issue in report["issues"]:
            issue_counts[str(issue).split(":")[0]] += 1
        for error in report.get("errors", []):
            error_counts[str(error).split(":")[0]] += 1
        for warning in report.get("warnings", []):
            warning_counts[str(warning).split(":")[0]] += 1
    return {
        "prepared_profiles": sum(1 for report in reports if report["prepared"]),
        "publication_valid_profiles": sum(1 for report in reports if report["prepared"] and report["publication_valid"]),
        "error_counts": dict(sorted(error_counts.items())),
        "warning_counts": dict(sorted(warning_counts.items())),
        "issue_counts": dict(sorted(issue_counts.items())),
    }


def write_csv(path: Path, reports: list[dict[str, Any]]) -> None:
    fields = [
        "dataset_id",
        "mode",
        "prepared",
        "corpus_type",
        "evaluation_split",
        "leakage_status",
        "publication_valid",
        "validation_status",
        "source_dataset",
        "sampling_method",
        "random_seed",
        "corpus_rows",
        "query_rows",
        "qrels_rows",
        "errors",
        "warnings",
        "issues",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for report in reports:
            counts = report.get("counts") or {}
            writer.writerow({
                "dataset_id": report["dataset_id"],
                "mode": report["mode"],
                "prepared": report["prepared"],
                "corpus_type": report.get("corpus_type", ""),
                "evaluation_split": report.get("evaluation_split", ""),
                "leakage_status": report.get("leakage_status", ""),
                "publication_valid": report.get("publication_valid", False),
                "validation_status": report.get("validation_status", ""),
                "source_dataset": report.get("source_dataset", ""),
                "sampling_method": report.get("sampling_method", ""),
                "random_seed": report.get("random_seed", ""),
                "corpus_rows": counts.get("corpus_rows", ""),
                "query_rows": counts.get("query_rows", ""),
                "qrels_rows": counts.get("qrels_rows", ""),
                "errors": ";".join(report.get("errors", [])),
                "warnings": ";".join(report.get("warnings", [])),
                "issues": ";".join(report.get("issues", [])),
            })


if __name__ == "__main__":
    raise SystemExit(main())
