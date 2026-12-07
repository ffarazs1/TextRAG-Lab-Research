"""Paper-ready leaderboard exports, plots, and statistical summaries."""

from __future__ import annotations

import io
import json
import math
import random
import zipfile
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from textrag_lab.core.results import load_json

DEFAULT_BOOTSTRAP_SEED = 20250806
DEFAULT_BOOTSTRAP_ITERATIONS = 2000


CORE_COLUMNS = [
    "run_id",
    "run_datetime",
    "run_status",
    "full_experiment",
    "requested_questions",
    "evaluated_questions",
    "available_questions",
    "coverage_pct",
    "manifest_status",
    "manifest_missing_field_count",
    "random_seed",
    "git_commit_sha",
    "git_dirty",
    "query_ids_fingerprint",
    "prompt_template_version",
    "source_revision",
    "publication_valid",
    "generator_revision",
    "generator_digest",
    "hardware_fingerprint",
    "dataset_id",
    "dataset_mode",
    "technique_id",
    "benchmark_id",
    "benchmark_status",
    "benchmark_count",
    "computed_benchmark_count",
    "computed_benchmarks",
    "benchmark_metrics",
    "generator",
    "generator_provider",
    "generator_mode",
    "generator_model",
    "generator_base_url",
    "generator_api_style",
    "embedding_model",
    "exact_match",
    "token_f1",
    "contains_answer",
    "recall_at_k",
    "precision_at_k",
    "mrr",
    "ndcg",
    "map",
    "average_latency_seconds",
]

OPTIONAL_METRIC_COLUMNS = [
    "mcq_accuracy",
    "invalid_response_rate",
    "citation_coverage",
    "citation_overlap_score",
    "unsupported_answer_flag",
    "compression_ratio",
    "correction_rate",
    "abstention_rate",
    "evidence_sufficient_initial_rate",
    "evidence_sufficient_final_rate",
    "revision_rate",
    "average_confidence_score",
    "median_confidence_score",
    "answer_rate",
    "coverage_rate",
    "selective_accuracy",
    "selective_risk",
    "warning_rate",
    "initial_critique_pass_rate",
    "final_critique_pass_rate",
    "security_warning_rate",
    "suspicious_chunk_rate",
    "average_injection_score",
    "max_injection_score",
    "trust_warning_rate",
    "privacy_warning_rate",
    "agent_failure_rate",
]

REPRODUCIBILITY_COLUMNS = [
    "run_id",
    "run_datetime",
    "run_status",
    "full_experiment",
    "requested_questions",
    "evaluated_questions",
    "available_questions",
    "coverage_pct",
    "dataset_id",
    "dataset_mode",
    "technique_id",
    "benchmark_id",
    "computed_benchmarks",
    "generator",
    "generator_provider",
    "generator_mode",
    "generator_model",
    "generator_base_url",
    "generator_api_style",
    "embedding_model",
    "reranker_model",
    "chunk_size",
    "overlap",
    "top_k",
    "sample_size",
    "manifest_status",
    "manifest_missing_field_count",
    "random_seed",
    "git_commit_sha",
    "git_dirty",
    "query_ids_fingerprint",
    "prompt_template_version",
    "source_revision",
    "publication_valid",
    "generator_revision",
    "generator_digest",
    "hardware_fingerprint",
    "corpus_fingerprint",
    "queries_fingerprint",
    "qrels_fingerprint",
]

METRIC_VALIDITY_NOTES = {
    "exact_match": "QA exact-match metric; compare only runs with the same dataset, split/profile, and answer normalization.",
    "token_f1": "QA token-overlap metric; compare only runs with the same dataset, split/profile, and answer normalization.",
    "contains_answer": "String containment QA metric; useful as a coarse answerability signal, not a substitute for judged correctness.",
    "mcq_accuracy": "Multiple-choice metric; meaningful only for MCQ datasets or benchmarks.",
    "invalid_response_rate": "Multiple-choice format metric; lower is better and only meaningful when MCQ parsing is used.",
    "recall_at_k": "Retrieval metric; compare only with the same corpus, chunking, embedding/index, and top-k.",
    "precision_at_k": "Retrieval metric; compare only with the same corpus, chunking, embedding/index, and top-k.",
    "mrr": "Retrieval ranking metric; compare only with the same corpus and relevance labels.",
    "ndcg": "Retrieval ranking metric; compare only with the same corpus and graded/binary relevance labels.",
    "map": "Retrieval ranking metric; compare only with the same corpus and relevance labels.",
    "citation_coverage": "Citation/faithfulness metric; meaningful only when the technique emits citations or evidence spans.",
    "citation_overlap_score": "Citation/faithfulness metric; meaningful only when cited evidence is available.",
    "unsupported_answer_flag": "Faithfulness risk metric; lower is better.",
    "compression_ratio": "Context-compression metric; lower is not automatically better unless answer quality is preserved.",
    "average_latency_seconds": "Efficiency metric; lower is better, but compare only under similar local hardware/model settings.",
    "total_latency_seconds": "Efficiency metric; lower is better, but depends on evaluated query count.",
}

LOWER_IS_BETTER_EXACT = {
    "average_latency_seconds",
    "total_latency_seconds",
    "latency",
    "generation_latency",
    "retrieval_latency",
    "invalid_response_rate",
    "unsupported_answer_flag",
    "compression_ratio",
    "selective_risk",
    "agent_failure_rate",
    "hallucination_rate",
    "unsupported_claim_rate",
    "prompt_injection_success_rate",
    "poisoning_success_rate",
    "context_position_sensitivity",
    "token_count",
    "cost_per_query",
    "memory_usage",
    "original_context_tokens",
    "compressed_context_tokens",
    "duplicate_chunk_count",
    "warning_rate",
    "security_warning_rate",
    "suspicious_chunk_rate",
    "trust_warning_rate",
    "privacy_warning_rate",
    "abstention_rate",
    "no_retrieval_rate",
    "average_correction_rounds",
    "average_revision_rounds",
    "average_agent_steps",
    "average_tool_calls",
}
LOWER_IS_BETTER_TOKENS = (
    "latency",
    "risk",
    "error",
    "failure",
    "unsupported",
    "invalid",
    "hallucination",
    "warning",
    "suspicious",
    "cost",
    "memory",
    "token_count",
)
COMPARABILITY_FIELDS = (
    "temperature",
    "max_tokens",
    "random_seed",
    "source_fingerprint",
    "registry_fingerprint",
    "content_equivalence_policy",
    "deduplicate_evaluation_queries",
    "dataset_id",
    "dataset_mode",
    "generator",
    "generator_provider",
    "generator_mode",
    "generator_model",
    "generator_base_url",
    "generator_api_style",
    "embedding_model",
    "reranker_model",
    "chunk_size",
    "overlap",
    "top_k",
    "benchmark_id",
    "computed_benchmarks",
    "benchmark_metrics",
    "prompt_template_version",
    "git_commit_sha",
    "source_revision",
    "generator_revision",
    "generator_digest",
    "publication_valid",
    "hardware_fingerprint",
    "query_ids_fingerprint",
    "evaluated_questions",
    "corpus_fingerprint",
    "queries_fingerprint",
    "qrels_fingerprint",
)

RETRIEVAL_COLUMNS = ["recall@k", "precision@k", "recall_at_k", "precision_at_k", "mrr", "ndcg", "map"]
FAITH_SECURITY_COLUMNS = [
    "citation_coverage",
    "citation_overlap_score",
    "unsupported_answer_flag",
    "warning_rate",
    "security_warning_rate",
    "suspicious_chunk_rate",
    "trust_warning_rate",
    "privacy_warning_rate",
]
METADATA_KEYS = [
    ("run_id", "Run ID"),
    ("dataset_id", "Dataset"),
    ("dataset_mode", "Dataset mode/profile"),
    ("technique_id", "Technique"),
    ("benchmark_id", "Benchmark(s)"),
    ("generator", "Generator"),
    ("embedding_model", "Embedding model"),
    ("reranker_model", "Reranker"),
    ("chunk_size", "Chunk size"),
    ("overlap", "Overlap"),
    ("top_k", "Top k"),
    ("random_seed", "Random seed"),
    ("prompt_template_version", "Prompt/template version"),
    ("manifest_status", "Run manifest status"),
    ("run_datetime", "Run date/time"),
]
METRIC_GROUPS = [
    (
        "QA metrics",
        {
            "exact_match",
            "token_f1",
            "contains_answer",
            "answer_rate",
            "coverage_rate",
            "accuracy_on_answered_only",
        },
    ),
    (
        "Retrieval metrics",
        {
            "recall_at_k",
            "hit_at_k",
            "precision_at_k",
            "mrr",
            "ndcg",
            "map",
            "retrieval_rate",
            "no_retrieval_rate",
            "unique_chunks_retrieved",
            "duplicate_chunk_count",
            "total_retrieved_chunks",
        },
    ),
    (
        "Efficiency metrics",
        {
            "total_latency_seconds",
            "average_latency_seconds",
            "latency",
            "generation_latency",
            "retrieval_latency",
        },
    ),
    ("MCQ metrics", {"mcq_accuracy", "invalid_response_rate"}),
    (
        "Faithfulness metrics",
        {
            "citation_coverage",
            "citation_overlap_score",
            "unsupported_answer_flag",
            "average_supported_claim_count",
            "average_unsupported_claim_count",
        },
    ),
    (
        "Compression metrics",
        {
            "original_context_tokens",
            "compressed_context_tokens",
            "compression_ratio",
            "compression_tool_call_rate",
        },
    ),
    (
        "Iterative/Decomposition metrics",
        {
            "actual_iterations",
            "number_of_subquestions",
            "average_final_context_chunks",
        },
    ),
    (
        "Corrective/Verifier/Self-RAG metrics",
        {
            "correction_rate",
            "abstention_rate",
            "evidence_sufficient_initial_rate",
            "evidence_sufficient_final_rate",
            "average_correction_rounds",
            "average_initial_sufficiency_score",
            "average_final_sufficiency_score",
            "initial_verification_pass_rate",
            "final_verification_pass_rate",
            "revision_rate",
            "average_initial_verification_score",
            "average_final_verification_score",
            "initial_critique_pass_rate",
            "final_critique_pass_rate",
            "warning_rate",
            "average_initial_support_score",
            "average_final_support_score",
            "average_revision_rounds",
        },
    ),
    (
        "Confidence metrics",
        {
            "average_confidence_score",
            "median_confidence_score",
            "selective_accuracy",
            "selective_risk",
            "average_retrieval_score_confidence",
            "average_evidence_overlap_confidence",
            "average_answer_support_confidence",
            "confidence_tool_call_rate",
        },
    ),
    (
        "Graph/RAPTOR/Agentic metrics",
        {
            "average_seed_chunks",
            "average_graph_expanded_chunks",
            "average_graph_expansion_depth",
            "graph_node_count",
            "graph_edge_count",
            "average_selected_summary_nodes",
            "average_selected_leaf_chunks",
            "average_final_evidence_count",
            "hierarchy_node_count",
            "hierarchy_edge_count",
            "hierarchy_levels",
            "average_agent_steps",
            "average_tool_calls",
            "retrieval_tool_call_rate",
            "verification_tool_call_rate",
            "average_unique_evidence_count",
            "agent_failure_rate",
        },
    ),
    (
        "Security/Privacy metrics",
        {
            "suspicious_chunk_rate",
            "average_injection_score",
            "max_injection_score",
            "removal_rate",
            "masking_rate",
            "security_warning_rate",
            "safe_context_retention_rate",
            "average_trust_score",
            "low_trust_chunk_rate",
            "trust_warning_rate",
            "trusted_context_retention_rate",
            "average_consistency_score",
            "average_lexical_quality_score",
            "average_metadata_trust_score",
            "blocked_chunk_rate",
            "allowed_context_rate",
            "redaction_rate",
            "privacy_warning_rate",
            "privacy_abstention_rate",
            "average_redacted_spans",
            "average_allowed_chunks",
            "average_blocked_chunks",
        },
    ),
]
QUALITY_COLUMNS = [
    "token_f1",
    "exact_match",
    "contains_answer",
    "mcq_accuracy",
    "recall_at_k",
    "ndcg",
]
PLOT_FORMATS = (".png", ".pdf", ".svg")
PLOT_DPI = 300
GRAYSCALE_COLORS = ("#111111", "#444444", "#777777", "#aaaaaa", "#d0d0d0", "#f0f0f0")
COLOR_PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
BAR_HATCHES = ("", "///", "\\\\\\", "xx", "..", "++")
SCATTER_MARKERS = ("o", "s", "^", "D", "P", "X")

XLSX_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
</Types>"""
XLSX_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"""
XLSX_WORKBOOK_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"""
XLSX_WORKBOOK = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets><sheet name="leaderboard" sheetId="1" r:id="rId1"/></sheets>
</workbook>"""
XLSX_STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>
<fills count="1"><fill><patternFill patternType="none"/></fill></fills>
<borders count="1"><border/></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>
</styleSheet>"""


def paper_leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    """Return a compact paper-ready leaderboard with available metric columns."""
    columns = [column for column in [*CORE_COLUMNS, *OPTIONAL_METRIC_COLUMNS] if column in df.columns]
    table = df.loc[:, columns].copy()
    rename = {
        "dataset_id": "dataset",
        "run_datetime": "date",
        "run_status": "status",
        "full_experiment": "full",
        "requested_questions": "requested_n",
        "evaluated_questions": "evaluated_n",
        "available_questions": "available_n",
        "coverage_pct": "coverage_%",
        "dataset_mode": "mode",
        "technique_id": "technique",
        "benchmark_id": "benchmarks_checked",
        "benchmark_count": "benchmarks_n",
        "computed_benchmark_count": "benchmarks_computed_n",
        "average_latency_seconds": "latency",
        "recall_at_k": "recall@k",
        "precision_at_k": "precision@k",
    }
    table = table.rename(columns=rename)
    if "date" in table.columns:
        dates = pd.to_datetime(table["date"], errors="coerce")
        table["date"] = dates.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    label_columns = {
        "run_id",
        "date",
        "status",
        "full",
        "dataset",
        "mode",
        "technique",
        "benchmarks_checked",
        "benchmark_status",
        "computed_benchmarks",
        "benchmark_metrics",
        "generator",
        "generator_provider",
        "generator_mode",
        "generator_model",
        "generator_base_url",
        "generator_api_style",
        "embedding_model",
    }
    metric_columns = [column for column in table.columns if column not in label_columns]
    for column in metric_columns:
        table[column] = pd.to_numeric(table[column], errors="coerce").round(4)
    return table


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    try:
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="leaderboard")
    except Exception:
        return minimal_xlsx_bytes(df)
    return output.getvalue()


def minimal_xlsx_bytes(df: pd.DataFrame) -> bytes:
    """Write a small XLSX workbook without optional Excel dependencies."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", XLSX_CONTENT_TYPES)
        archive.writestr("_rels/.rels", XLSX_RELS)
        archive.writestr("xl/_rels/workbook.xml.rels", XLSX_WORKBOOK_RELS)
        archive.writestr("xl/workbook.xml", XLSX_WORKBOOK)
        archive.writestr("xl/styles.xml", XLSX_STYLES)
        archive.writestr("xl/worksheets/sheet1.xml", worksheet_xml(df))
    return output.getvalue()


def worksheet_xml(df: pd.DataFrame) -> str:
    rows = []
    values = [list(df.columns), *df.fillna("").values.tolist()]
    for row_index, row in enumerate(values, start=1):
        cells = []
        for column_index, value in enumerate(row, start=1):
            ref = f"{excel_column_name(column_index)}{row_index}"
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                cells.append(f'<c r="{ref}"><v>{value}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape_xml(str(value))}</t></is></c>')
        rows.append(f'<row r="{row_index}">{"".join(cells)}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(rows)}</sheetData>'
        "</worksheet>"
    )


def excel_column_name(index: int) -> str:
    name = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def escape_xml(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def dataframe_to_latex_bytes(df: pd.DataFrame) -> bytes:
    latex = df.to_latex(index=False, escape=True, na_rep="")
    return latex.encode("utf-8")


def dataframe_to_markdown_bytes(df: pd.DataFrame) -> bytes:
    try:
        markdown = df.to_markdown(index=False)
    except Exception:
        markdown = simple_markdown_table(df)
    return markdown.encode("utf-8")


def simple_markdown_table(df: pd.DataFrame) -> str:
    columns = [str(column) for column in df.columns]
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in df.iterrows():
        rows.append("| " + " | ".join("" if pd.isna(row[column]) else str(row[column]) for column in df.columns) + " |")
    return "\n".join(rows)


def create_artifact_zip(runs: list[dict[str, Any]], selected_run_ids: list[str]) -> bytes:
    """Zip known artifacts for selected runs."""
    selected = {run_id for run_id in selected_run_ids}
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for run in runs:
            if run.get("run_id") not in selected:
                continue
            for artifact_name, path in (run.get("artifacts") or {}).items():
                if isinstance(path, Path) and path.exists():
                    archive.write(path, f"{run['run_id']}/{artifact_name}")
    return output.getvalue()


def reproducibility_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return run configuration metadata that can be copied into a methods appendix."""
    columns = [column for column in REPRODUCIBILITY_COLUMNS if column in df.columns]
    table = df.loc[:, columns].copy() if columns else pd.DataFrame()
    if "run_datetime" in table.columns:
        dates = pd.to_datetime(table["run_datetime"], errors="coerce")
        table["run_datetime"] = dates.dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    return table


def metric_validity_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return paper-facing notes for metrics that appear in the visible/exported results."""
    rows = []
    for metric_name, note in METRIC_VALIDITY_NOTES.items():
        if metric_name in df.columns and pd.to_numeric(df[metric_name], errors="coerce").notna().any():
            rows.append(
                {
                    "metric": metric_name,
                    "direction": "lower is better" if lower_is_better_metric(metric_name) else "higher is better",
                    "paper_use_note": note,
                }
            )
    return pd.DataFrame(rows)


def paper_readiness_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Return checklist rows describing whether visible/exported runs are paper-comparable."""
    total = len(df)
    if total == 0:
        return [{"check": "Runs available", "status": "fail", "detail": "No runs are included."}]
    completed = int((df.get("run_status", pd.Series(dtype=object)).astype(str).isin({"complete", "completed"})).sum()) if "run_status" in df.columns else 0
    full = int((df.get("full_experiment", pd.Series(dtype=object)).astype(str) == "yes").sum()) if "full_experiment" in df.columns else 0
    datasets = sorted(str(value) for value in df.get("dataset_id", pd.Series(dtype=object)).dropna().unique())
    generators = sorted(str(value) for value in df.get("generator", pd.Series(dtype=object)).dropna().unique())
    benchmark_statuses = sorted(str(value) for value in df.get("benchmark_status", pd.Series(dtype=object)).dropna().unique())
    evaluated_counts = sorted(str(value) for value in df.get("evaluated_questions", pd.Series(dtype=object)).dropna().unique())
    manifest_statuses = sorted(str(value) for value in df.get("manifest_status", pd.Series(dtype=object)).dropna().unique())
    rows = [
        {
            "check": "Completed runs",
            "status": "pass" if completed == total else "review",
            "detail": f"{completed}/{total} runs are complete.",
        },
        {
            "check": "Full experiments",
            "status": "pass" if full == total else "review",
            "detail": f"{full}/{total} runs are marked full.",
        },
        {
            "check": "Dataset consistency",
            "status": "pass" if len(datasets) == 1 else "review",
            "detail": ", ".join(datasets) if datasets else "No dataset metadata.",
        },
        {
            "check": "Generator consistency",
            "status": "pass" if len(generators) <= 1 else "review",
            "detail": ", ".join(generators) if generators else "No generator metadata.",
        },
        {
            "check": "Evaluated N consistency",
            "status": "pass" if len(evaluated_counts) <= 1 else "review",
            "detail": ", ".join(evaluated_counts) if evaluated_counts else "No evaluated count metadata.",
        },
        {
            "check": "Benchmark computation",
            "status": "pass" if benchmark_statuses == ["computed"] else "review",
            "detail": ", ".join(benchmark_statuses) if benchmark_statuses else "No benchmark status metadata.",
        },
        {
            "check": "Run manifests",
            "status": "pass" if manifest_statuses == ["complete"] else "review",
            "detail": ", ".join(manifest_statuses) if manifest_statuses else "No run manifest metadata.",
        },
    ]
    return rows


def single_run_metadata(run: dict[str, Any], config: dict[str, Any], metrics_payload: dict[str, Any]) -> dict[str, Any]:
    """Return report metadata for one run, preferring explicit config values."""
    return {
        "run_id": run.get("run_id", ""),
        "dataset_id": config.get("dataset_id") or metrics_payload.get("dataset_id") or run.get("dataset_id", ""),
        "dataset_mode": config.get("dataset_mode")
        or config.get("mode")
        or config.get("profile")
        or metrics_payload.get("dataset_mode")
        or run.get("dataset_mode", ""),
        "technique_id": config.get("technique_id") or metrics_payload.get("technique") or run.get("technique_id", ""),
        "benchmark_id": format_config_benchmarks(config) or metrics_payload.get("benchmark_ids") or run.get("benchmark_id", ""),
        "benchmark_status": run.get("benchmark_status", ""),
        "computed_benchmarks": run.get("computed_benchmarks", ""),
        "benchmark_metrics": run.get("benchmark_metrics", ""),
        "generator": run.get("generator") or format_config_generator(config),
        "embedding_model": config.get("embedding_model") or run.get("embedding_model", ""),
        "reranker_model": config.get("reranker_model") or config.get("reranker") or run.get("reranker_model", ""),
        "run_status": run.get("run_status", ""),
        "full_experiment": run.get("full_experiment", ""),
        "requested_questions": run.get("requested_questions", ""),
        "evaluated_questions": run.get("evaluated_questions", ""),
        "available_questions": run.get("available_questions", ""),
        "coverage_pct": run.get("coverage_pct", ""),
        "chunk_size": config.get("chunk_size") or run.get("chunk_size", ""),
        "overlap": config.get("overlap") or run.get("overlap", ""),
        "top_k": config.get("top_k") or metrics_payload.get("top_k") or run.get("top_k", ""),
        "random_seed": config.get("random_seed") or metrics_payload.get("random_seed") or run.get("random_seed", ""),
        "prompt_template_version": config.get("prompt_template_version") or metrics_payload.get("prompt_template_version") or run.get("prompt_template_version", ""),
        "manifest_status": run.get("manifest_status", ""),
        "run_datetime": run.get("run_datetime", ""),
    }


def single_run_metric_rows(metrics_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Return every aggregate metric from metrics.json plus latency values."""
    metrics = metrics_payload.get("metrics", {})
    rows = [
        {"group": metric_group(name), "metric": name, "value": value}
        for name, value in sorted(metrics.items())
    ] if isinstance(metrics, dict) else []
    latency = metrics_payload.get("latency", {})
    if isinstance(latency, dict):
        latency_map = {
            "total_latency_seconds": latency.get("total_seconds"),
            "average_latency_seconds": latency.get("average_seconds"),
        }
        for name, value in latency_map.items():
            if value is not None and not any(row["metric"] == name for row in rows):
                rows.append({"group": "Efficiency metrics", "metric": name, "value": value})
    return sorted(rows, key=lambda row: (str(row["group"]), str(row["metric"])))


def grouped_single_run_metrics(metrics_payload: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in single_run_metric_rows(metrics_payload):
        grouped.setdefault(str(row["group"]), []).append(row)
    return grouped


def benchmark_result_rows(metrics_payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for result in metrics_payload.get("benchmark_results", []):
        if not isinstance(result, dict):
            continue
        rows.append(
            {
                "benchmark_id": result.get("benchmark_id", ""),
                "display_name": result.get("display_name", ""),
                "protocol": result.get("protocol", ""),
                "status": result.get("status", ""),
                "metrics": ", ".join(str(metric) for metric in result.get("metrics", []) if metric),
                "message": result.get("message", ""),
            }
        )
    return rows


def single_run_report_markdown(run: dict[str, Any], config: dict[str, Any], metrics_payload: dict[str, Any]) -> str:
    metadata = single_run_metadata(run, config, metrics_payload)
    grouped = grouped_single_run_metrics(metrics_payload)
    lines = ["# Single Run Report", ""]
    lines.extend(markdown_table(metadata_rows(metadata), ("Field", "Value")))
    lines.extend(["", "## Aggregate Metrics", ""])
    if grouped:
        for group_name, rows in grouped.items():
            lines.extend([f"### {group_name}", ""])
            lines.extend(markdown_table(metric_markdown_rows(rows), ("Metric", "Value")))
            lines.append("")
    else:
        lines.append("No aggregate metrics were available.")
    lines.extend(["", "## Benchmark Routing Results", ""])
    benchmark_rows = benchmark_result_rows(metrics_payload)
    lines.extend(markdown_table(benchmark_rows, ("benchmark_id", "display_name", "protocol", "status", "metrics", "message")) if benchmark_rows else ["No benchmark routing results were available."])
    return "\n".join(lines).rstrip() + "\n"


def single_run_report_latex(run: dict[str, Any], config: dict[str, Any], metrics_payload: dict[str, Any]) -> str:
    metadata = pd.DataFrame(metadata_rows(single_run_metadata(run, config, metrics_payload)))
    metrics = pd.DataFrame(single_run_metric_rows(metrics_payload))
    benchmarks = pd.DataFrame(benchmark_result_rows(metrics_payload))
    parts = [
        "\\section*{Single Run Report}",
        "\\subsection*{Run Metadata}",
        metadata.to_latex(index=False, escape=True) if not metadata.empty else "No metadata available.",
        "\\subsection*{Aggregate Metrics}",
        metrics.to_latex(index=False, escape=True) if not metrics.empty else "No aggregate metrics available.",
        "\\subsection*{Benchmark Routing Results}",
        benchmarks.to_latex(index=False, escape=True) if not benchmarks.empty else "No benchmark routing results available.",
    ]
    return "\n\n".join(parts) + "\n"


def single_run_report_zip_bytes(run: dict[str, Any], config: dict[str, Any], metrics_payload: dict[str, Any]) -> bytes:
    output = io.BytesIO()
    artifacts = run.get("artifacts") or {}
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("single_run_report.md", single_run_report_markdown(run, config, metrics_payload))
        archive.writestr("single_run_report.tex", single_run_report_latex(run, config, metrics_payload))
        archive.writestr("single_run_metrics.csv", dataframe_to_csv_bytes(pd.DataFrame(single_run_metric_rows(metrics_payload))))
        archive.writestr("single_run_metrics.tex", dataframe_to_latex_bytes(pd.DataFrame(single_run_metric_rows(metrics_payload))))
        for artifact_name in ("config.yaml", "metrics.json", "rag_card.md", "run_manifest.json"):
            path = artifacts.get(artifact_name)
            if isinstance(path, Path) and path.exists():
                archive.write(path, artifact_name)
    return output.getvalue()


def create_single_run_export(
    *,
    run: dict[str, Any],
    config: dict[str, Any],
    metrics_payload: dict[str, Any],
    project_root: Path,
) -> dict[str, Any]:
    """Create a paper export folder for one selected run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    export_dir = project_root / "runs" / "paper_exports" / f"single_run_{timestamp}"
    export_dir.mkdir(parents=True, exist_ok=True)

    metric_df = pd.DataFrame(single_run_metric_rows(metrics_payload))
    metric_df.to_csv(export_dir / "single_run_metrics.csv", index=False)
    (export_dir / "single_run_metrics.tex").write_bytes(dataframe_to_latex_bytes(metric_df))
    (export_dir / "single_run_report.md").write_text(
        single_run_report_markdown(run, config, metrics_payload),
        encoding="utf-8",
    )
    (export_dir / "single_run_report.tex").write_text(
        single_run_report_latex(run, config, metrics_payload),
        encoding="utf-8",
    )

    artifacts = run.get("artifacts") or {}
    for artifact_name in ("config.yaml", "metrics.json", "rag_card.md", "run_manifest.json"):
        path = artifacts.get(artifact_name)
        if isinstance(path, Path) and path.exists():
            shutil.copy2(path, export_dir / artifact_name)

    zip_path = export_dir.with_suffix(".zip")
    zip_directory(export_dir, zip_path)
    return {"export_dir": export_dir, "zip_path": zip_path}


def metric_group(metric_name: str) -> str:
    for group_name, metric_names in METRIC_GROUPS:
        if metric_name in metric_names:
            return group_name
    return "Other metrics"


def format_config_benchmarks(config: dict[str, Any]) -> str:
    benchmark_ids = config.get("benchmark_ids")
    if isinstance(benchmark_ids, list) and benchmark_ids:
        return ", ".join(str(benchmark_id) for benchmark_id in benchmark_ids)
    return str(config.get("benchmark_id") or "")


def format_config_generator(config: dict[str, Any]) -> str:
    mode = str(config.get("generator_mode") or "").strip()
    model = str(config.get("generator_model") or "").strip()
    return f"{mode}:{model}" if mode and model else mode or model


def metadata_rows(metadata: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"Field": label, "Value": format_report_value(metadata.get(key))}
        for key, label in METADATA_KEYS
    ]


def metric_markdown_rows(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"Metric": str(row.get("metric", "")), "Value": format_report_value(row.get("value"))} for row in rows]


def markdown_table(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> list[str]:
    output = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        output.append("| " + " | ".join(escape_markdown(format_report_value(row.get(column))) for column in columns) + " |")
    return output


def format_report_value(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=True)
    text = str(value)
    return text if text else "NA"


def escape_markdown(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def create_paper_export(
    *,
    runs: list[dict[str, Any]],
    leaderboard: pd.DataFrame,
    project_root: Path,
    selected_run_ids: list[str],
    comparison_metric: str,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    plot_style: str = "grayscale",
    top_n_techniques: int | None = None,
) -> dict[str, Any]:
    """Create a paper-ready export folder and return path metadata."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    export_dir = project_root / "runs" / "paper_exports" / f"export_{timestamp}"
    plots_dir = export_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    leaderboard.to_csv(export_dir / "leaderboard.csv", index=False)
    (export_dir / "leaderboard.xlsx").write_bytes(dataframe_to_excel_bytes(leaderboard))
    (export_dir / "leaderboard.tex").write_bytes(dataframe_to_latex_bytes(leaderboard))
    (export_dir / "leaderboard.md").write_bytes(dataframe_to_markdown_bytes(leaderboard))
    reproducibility = reproducibility_table(leaderboard)
    metric_validity = metric_validity_table(leaderboard)
    readiness = pd.DataFrame(paper_readiness_rows(leaderboard))
    if not reproducibility.empty:
        reproducibility.to_csv(export_dir / "reproducibility_metadata.csv", index=False)
        (export_dir / "reproducibility_metadata.tex").write_bytes(dataframe_to_latex_bytes(reproducibility))
        (export_dir / "reproducibility_metadata.md").write_bytes(dataframe_to_markdown_bytes(reproducibility))
    if not metric_validity.empty:
        metric_validity.to_csv(export_dir / "metric_validity_notes.csv", index=False)
        (export_dir / "metric_validity_notes.md").write_bytes(dataframe_to_markdown_bytes(metric_validity))
    readiness.to_csv(export_dir / "paper_readiness_checklist.csv", index=False)
    (export_dir / "paper_readiness_checklist.md").write_bytes(dataframe_to_markdown_bytes(readiness))

    plot_paths = save_paper_plots(
        leaderboard,
        plots_dir,
        plot_style=plot_style,
        top_n_techniques=top_n_techniques,
    )
    stats = multi_run_comparison_summary(
        runs,
        selected_run_ids,
        comparison_metric,
        bootstrap_seed=bootstrap_seed,
    )
    stats["all_metric_pairwise"] = all_metric_pairwise_rows_for_export(
        runs,
        selected_run_ids,
        stats,
        bootstrap_seed=bootstrap_seed,
    )
    (export_dir / "stats_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    ranking = pd.DataFrame(stats.get("ranking", []))
    pairwise = pd.DataFrame(stats.get("all_metric_pairwise") or stats.get("pairwise", []))
    benchmark_matrix = pd.DataFrame(stats.get("benchmark_metric_matrix", []))
    metric_rankings = pd.DataFrame(stats.get("metric_rankings", []))
    if not ranking.empty:
        ranking.to_csv(export_dir / "comparison_ranking.csv", index=False)
        (export_dir / "comparison_ranking.tex").write_bytes(dataframe_to_latex_bytes(ranking))
        (export_dir / "comparison_ranking.md").write_bytes(dataframe_to_markdown_bytes(ranking))
    if not pairwise.empty:
        pairwise.to_csv(export_dir / "comparison_pairwise.csv", index=False)
        (export_dir / "comparison_pairwise.tex").write_bytes(dataframe_to_latex_bytes(pairwise))
        (export_dir / "comparison_pairwise.md").write_bytes(dataframe_to_markdown_bytes(pairwise))
    if not benchmark_matrix.empty:
        benchmark_matrix.to_csv(export_dir / "comparison_all_benchmark_metrics.csv", index=False)
        (export_dir / "comparison_all_benchmark_metrics.tex").write_bytes(dataframe_to_latex_bytes(benchmark_matrix))
        (export_dir / "comparison_all_benchmark_metrics.md").write_bytes(dataframe_to_markdown_bytes(benchmark_matrix))
    if not metric_rankings.empty:
        metric_rankings.to_csv(export_dir / "comparison_metric_winners.csv", index=False)
        (export_dir / "comparison_metric_winners.tex").write_bytes(dataframe_to_latex_bytes(metric_rankings))
        (export_dir / "comparison_metric_winners.md").write_bytes(dataframe_to_markdown_bytes(metric_rankings))
    (export_dir / "paper_results_summary.md").write_text(
        paper_summary_markdown(leaderboard, stats, plot_paths),
        encoding="utf-8",
    )

    zip_path = export_dir.with_suffix(".zip")
    zip_directory(export_dir, zip_path)
    return {"export_dir": export_dir, "zip_path": zip_path, "plots": plot_paths, "stats": stats}


def save_paper_plots(
    leaderboard: pd.DataFrame,
    plots_dir: Path,
    *,
    plot_style: str = "grayscale",
    top_n_techniques: int | None = None,
) -> list[str]:
    """Save publication plots in PNG, PDF, and SVG formats."""
    try:
        import matplotlib.pyplot as plt
    except Exception:
        (plots_dir / "plots_unavailable.txt").write_text(
            "matplotlib is not available; plots were not generated.",
            encoding="utf-8",
        )
        return []

    apply_publication_style(plt)
    metric = choose_quality_metric(leaderboard)
    plot_df = leaderboard.copy()
    if "technique" not in plot_df.columns:
        plot_df["technique"] = plot_df["technique_id"] if "technique_id" in plot_df.columns else "All runs"
    if "dataset" not in plot_df.columns and "dataset_id" in plot_df.columns:
        plot_df["dataset"] = plot_df["dataset_id"]
    plot_df = filter_top_techniques(plot_df, metric, top_n_techniques)
    use_color = plot_style == "color"
    captions: list[tuple[str, str]] = []
    saved: list[str] = []

    if metric:
        caption = f"Mean {format_metric_label(metric)} by RAG technique."
        fig, ax = plt.subplots(figsize=(8.2, 5.2))
        technique_means = mean_by_category(plot_df, "technique", metric).sort_values(ascending=False)
        draw_single_bar(ax, technique_means, use_color=use_color)
        ax.set_title("Technique Performance")
        ax.set_xlabel("Technique")
        ax.set_ylabel(f"Mean {format_metric_label(metric)}")
        finish_axes(ax)
        add_caption(fig, caption)
        saved.extend(save_figure(fig, plots_dir / "technique_performance_bar_plot"))
        captions.append(("Technique performance bar plot", caption))
        plt.close(fig)

    latency_col = "latency" if "latency" in leaderboard.columns else "average_latency_seconds"
    if metric and latency_col in leaderboard.columns:
        caption = f"Per-run latency compared with {format_metric_label(metric)}; each marker is one run."
        fig, ax = plt.subplots(figsize=(7.4, 5.2))
        draw_latency_scatter(ax, plot_df, latency_col, metric, use_color=use_color)
        ax.set_title("Latency-Quality Trade-off")
        ax.set_xlabel("Average latency (seconds)")
        ax.set_ylabel(format_metric_label(metric))
        finish_axes(ax)
        ax.legend(fontsize=8, frameon=False, loc="best")
        add_caption(fig, caption)
        saved.extend(save_figure(fig, plots_dir / "latency_quality_scatter_plot"))
        captions.append(("Latency-quality scatter plot", caption))
        plt.close(fig)

    if metric and "dataset" in plot_df.columns:
        caption = f"Dataset-wise mean {format_metric_label(metric)}, grouped by technique when multiple techniques are available."
        fig, ax = plt.subplots(figsize=(8.8, 5.4))
        draw_grouped_bar(ax, plot_df, index_col="dataset", group_col="technique", value_col=metric, use_color=use_color)
        ax.set_title("Dataset-wise Performance")
        ax.set_xlabel("Dataset")
        ax.set_ylabel(f"Mean {format_metric_label(metric)}")
        finish_axes(ax)
        place_legend(ax)
        add_caption(fig, caption)
        saved.extend(save_figure(fig, plots_dir / "dataset_wise_performance_plot"))
        captions.append(("Dataset-wise performance plot", caption))
        plt.close(fig)

    retrieval_caption = "Mean retrieval metrics grouped by technique."
    retrieval_paths = save_metric_group_plot(
        plot_df,
        plots_dir,
        RETRIEVAL_COLUMNS,
        "retrieval_metrics_grouped_bar_plot",
        "Retrieval Metrics",
        retrieval_caption,
        use_color=use_color,
    )
    saved.extend(retrieval_paths)
    if retrieval_paths:
        captions.append(("Retrieval metrics grouped bar plot", retrieval_caption))

    faith_caption = "Mean faithfulness and security metrics grouped by technique."
    faith_paths = save_metric_group_plot(
        plot_df,
        plots_dir,
        FAITH_SECURITY_COLUMNS,
        "faithfulness_security_metrics_plot",
        "Faithfulness and Security Metrics",
        faith_caption,
        use_color=use_color,
    )
    saved.extend(faith_paths)
    if faith_paths:
        captions.append(("Faithfulness/security metrics plot", faith_caption))

    if captions:
        write_plot_captions(captions, plots_dir)
    return saved


def save_metric_group_plot(
    df: pd.DataFrame,
    plots_dir: Path,
    columns: list[str],
    stem: str,
    title: str,
    caption: str,
    *,
    use_color: bool,
) -> list[str]:
    available = [column for column in columns if column in df.columns and pd.to_numeric(df[column], errors="coerce").notna().any()]
    if not available:
        return []
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    metric_df = df[["technique", *available]].copy() if "technique" in df.columns else df[available].copy()
    if "technique" not in metric_df.columns:
        metric_df["technique"] = "All runs"
    rows = []
    for technique, group in metric_df.groupby("technique", dropna=False):
        row = {"technique": str(technique)}
        for column in available:
            row[column] = pd.to_numeric(group[column], errors="coerce").mean()
        rows.append(row)
    grouped = pd.DataFrame(rows).set_index("technique")
    draw_metric_grouped_bar(ax, grouped.T, use_color=use_color)
    ax.set_title(title)
    ax.set_xlabel("Metric")
    ax.set_ylabel("Mean score")
    finish_axes(ax)
    place_legend(ax)
    add_caption(fig, caption)
    saved = save_figure(fig, plots_dir / stem)
    plt.close(fig)
    return saved


def save_figure(fig: Any, stem: Path) -> list[str]:
    saved = []
    for suffix in PLOT_FORMATS:
        path = stem.with_suffix(suffix)
        fig.savefig(path, bbox_inches="tight", dpi=PLOT_DPI)
        saved.append(str(path))
    return saved


def apply_publication_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "black",
            "axes.labelsize": 10,
            "axes.titlesize": 12,
            "xtick.labelsize": 8,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "font.size": 10,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def filter_top_techniques(df: pd.DataFrame, metric: str, top_n: int | None) -> pd.DataFrame:
    if not metric or not top_n or top_n <= 0 or "technique" not in df.columns:
        return df.copy()
    scores = mean_by_category(df, "technique", metric).sort_values(ascending=False)
    keep = {str(value) for value in scores.head(top_n).index}
    return df[df["technique"].astype(str).isin(keep)].copy()


def mean_by_category(df: pd.DataFrame, category: str, metric: str) -> pd.Series:
    plot_df = df[[category, metric]].copy()
    plot_df[category] = plot_df[category].fillna("Unknown").astype(str)
    plot_df[metric] = pd.to_numeric(plot_df[metric], errors="coerce")
    return plot_df.dropna(subset=[metric]).groupby(category)[metric].mean()


def palette(use_color: bool, count: int) -> list[str]:
    source = COLOR_PALETTE if use_color else GRAYSCALE_COLORS
    return [source[index % len(source)] for index in range(count)]


def draw_single_bar(ax: Any, values: pd.Series, *, use_color: bool) -> None:
    colors = palette(use_color, len(values))
    bars = ax.bar(range(len(values)), values.to_numpy(dtype=float), color=colors, edgecolor="black", linewidth=0.8)
    if not use_color:
        for index, bar in enumerate(bars):
            bar.set_hatch(BAR_HATCHES[index % len(BAR_HATCHES)])
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels([str(value) for value in values.index], rotation=35, ha="right")


def draw_grouped_bar(
    ax: Any,
    df: pd.DataFrame,
    *,
    index_col: str,
    group_col: str,
    value_col: str,
    use_color: bool,
) -> None:
    plot_df = df[[index_col, group_col, value_col]].copy()
    plot_df[index_col] = plot_df[index_col].fillna("Unknown").astype(str)
    plot_df[group_col] = plot_df[group_col].fillna("Unknown").astype(str)
    plot_df[value_col] = pd.to_numeric(plot_df[value_col], errors="coerce")
    grouped = plot_df.dropna(subset=[value_col]).pivot_table(
        index=index_col,
        columns=group_col,
        values=value_col,
        aggfunc="mean",
    )
    draw_metric_grouped_bar(ax, grouped, use_color=use_color)
    ax.set_xticklabels([str(value) for value in grouped.index], rotation=35, ha="right")


def draw_metric_grouped_bar(ax: Any, grouped: pd.DataFrame, *, use_color: bool) -> None:
    grouped = grouped.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if grouped.empty:
        return
    x_positions = list(range(len(grouped.index)))
    columns = [str(column) for column in grouped.columns]
    width = min(0.8 / max(len(columns), 1), 0.22)
    offsets = [(index - (len(columns) - 1) / 2) * width for index in range(len(columns))]
    colors = palette(use_color, len(columns))
    for index, column in enumerate(grouped.columns):
        heights = pd.to_numeric(grouped[column], errors="coerce").to_numpy(dtype=float)
        bars = ax.bar(
            [x + offsets[index] for x in x_positions],
            heights,
            width=width,
            label=str(column),
            color=colors[index],
            edgecolor="black",
            linewidth=0.8,
        )
        if not use_color:
            for bar in bars:
                bar.set_hatch(BAR_HATCHES[index % len(BAR_HATCHES)])
    ax.set_xticks(x_positions)
    ax.set_xticklabels([format_metric_label(str(value)) for value in grouped.index], rotation=35, ha="right")


def draw_latency_scatter(ax: Any, df: pd.DataFrame, latency_col: str, metric: str, *, use_color: bool) -> None:
    plot_df = df[["technique", latency_col, metric]].copy()
    plot_df["technique"] = plot_df["technique"].fillna("Unknown").astype(str)
    plot_df[latency_col] = pd.to_numeric(plot_df[latency_col], errors="coerce")
    plot_df[metric] = pd.to_numeric(plot_df[metric], errors="coerce")
    plot_df = plot_df.dropna(subset=[latency_col, metric])
    techniques = list(plot_df["technique"].drop_duplicates())
    colors = palette(use_color, len(techniques))
    for index, technique in enumerate(techniques):
        group = plot_df[plot_df["technique"] == technique]
        ax.scatter(
            group[latency_col],
            group[metric],
            label=technique,
            marker=SCATTER_MARKERS[index % len(SCATTER_MARKERS)],
            facecolor=colors[index],
            edgecolor="black",
            linewidth=0.8,
            alpha=0.9,
        )


def finish_axes(ax: Any) -> None:
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def place_legend(ax: Any) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))


def add_caption(fig: Any, caption: str) -> None:
    fig.subplots_adjust(bottom=0.28, right=0.82)
    fig.text(0.01, 0.02, f"Caption: {caption}", ha="left", va="bottom", fontsize=8, wrap=True)


def write_plot_captions(captions: list[tuple[str, str]], plots_dir: Path) -> None:
    lines = ["# Figure Captions", ""]
    for index, (title, caption) in enumerate(captions, start=1):
        lines.append(f"Figure {index}. {title}. {caption}")
    (plots_dir / "figure_captions.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def format_metric_label(metric: str) -> str:
    labels = {
        "token_f1": "Token F1",
        "exact_match": "Exact Match",
        "contains_answer": "Contains Answer",
        "mcq_accuracy": "MCQ Accuracy",
        "recall@k": "Recall@k",
        "precision@k": "Precision@k",
        "recall_at_k": "Recall@k",
        "precision_at_k": "Precision@k",
        "mrr": "MRR",
        "ndcg": "NDCG",
        "map": "MAP",
    }
    return labels.get(metric, metric.replace("_", " ").title())


def choose_quality_metric(df: pd.DataFrame) -> str:
    for column in QUALITY_COLUMNS:
        candidate = column
        if candidate not in df.columns and column == "recall_at_k":
            candidate = "recall@k"
        if candidate in df.columns and pd.to_numeric(df[candidate], errors="coerce").notna().any():
            return candidate
    return ""


def statistical_summary(
    runs: list[dict[str, Any]],
    selected_run_ids: list[str],
    metric: str,
    *,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compare two selected runs using paired per-query metric values when available."""
    selected = [run for run in runs if run.get("run_id") in set(selected_run_ids)]
    summary: dict[str, Any] = {
        "metric": metric,
        "selected_run_ids": selected_run_ids,
        "status": "unavailable",
        "reason": "",
    }
    if len(selected) < 2:
        summary["reason"] = "Select at least two runs for statistical comparison."
        return summary
    left, right = selected[:2]
    comparable = comparability_report(left, right)
    if not comparable["comparable"]:
        summary.update(
            {
                "status": "non_comparable",
                "reason": "Paired statistical tests require matching datasets, profiles, query sets, run settings, benchmark sets, evaluated queries, and fingerprints.",
                "comparability": comparable,
            }
        )
        return summary
    left_values = per_query_metric(left, metric)
    right_values = per_query_metric(right, metric)
    paired = pair_values(left_values, right_values)["pairs"]
    expected_ids = set(per_query_metric_keys(left))
    if set(left_values) != expected_ids or set(right_values) != expected_ids:
        summary["reason"] = "Missing or non-finite paired metric values; complete finite pairs are required."
        summary["excluded_query_ids"] = sorted(expected_ids - (set(left_values) & set(right_values)))
        return summary
    if not paired:
        summary["reason"] = f"No paired per-query values found for metric '{metric}'."
        return summary
    higher_better = higher_is_better_metric(metric)
    oriented_diffs = oriented_differences(paired, higher_better)
    raw_diffs = [a - b for a, b in paired]
    summary.update(
        {
            "status": "computed",
            "run_a": left.get("run_id"),
            "run_b": right.get("run_id"),
            "higher_is_better": higher_better,
            "direction": "higher is better" if higher_better else "lower is better",
            "paired_count": len(oriented_diffs),
            "win_count": sum(1 for diff in oriented_diffs if diff > 0),
            "loss_count": sum(1 for diff in oriented_diffs if diff < 0),
            "tie_count": sum(1 for diff in oriented_diffs if diff == 0),
            "mean_difference": mean(oriented_diffs),
            "raw_mean_difference_a_minus_b": mean(raw_diffs),
            "effect_size_cohens_dz": paired_effect_size(oriented_diffs),
            "effect_size_rank_biserial": paired_rank_biserial(oriented_diffs),
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_iterations": DEFAULT_BOOTSTRAP_ITERATIONS,
            "bootstrap_ci_95": bootstrap_ci(oriented_diffs, seed=bootstrap_seed),
            "wilcoxon": wilcoxon_test(oriented_diffs),
            "comparability": comparable,
        }
    )
    return summary


def multi_run_comparison_summary(
    runs: list[dict[str, Any]],
    selected_run_ids: list[str],
    metric: str,
    *,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compare two or more selected runs with paper-ready ranking and pairwise rows."""
    selected = [run for run in runs if run.get("run_id") in set(selected_run_ids)]
    summary: dict[str, Any] = {
        "metric": metric,
        "selected_run_ids": selected_run_ids,
        "status": "unavailable",
        "reason": "",
        "ranking": [],
        "pairwise": [],
        "benchmark_metric_matrix": [],
        "metric_rankings": [],
        "warnings": [],
        "bootstrap_seed": bootstrap_seed,
    }
    if len(selected) < 2:
        summary["reason"] = "Select at least two runs for comparison."
        return summary

    higher_better = higher_is_better_metric(metric)
    benchmark_metric_names = selected_benchmark_metric_names(selected)
    benchmark_metric_matrix = benchmark_metric_rows(selected, benchmark_metric_names)
    metric_rankings = all_metric_ranking_rows(selected, benchmark_metric_names)
    warnings = comparability_warnings(selected)
    ranking = []
    per_query_values = {}
    for run in selected:
        run_id = str(run.get("run_id") or "")
        values = per_query_metric(run, metric)
        per_query_values[run_id] = values
        metric_mean = mean(values.values())
        if metric_mean is None:
            metric_mean = numeric_or_none(run.get(metric))
        ranking.append(
            {
                "rank": 0,
                "run_id": run_id,
                "dataset": run.get("dataset_id", ""),
                "mode": run.get("dataset_mode", ""),
                "technique": run.get("technique_id", ""),
                "benchmarks_checked": run.get("benchmark_id", ""),
                "benchmark_status": run.get("benchmark_status", ""),
                "status": run.get("run_status", ""),
                "full": run.get("full_experiment", ""),
                "requested_n": run.get("requested_questions", ""),
                "evaluated_n": run.get("evaluated_questions", ""),
                "metric_mean": metric_mean,
                "paired_values_n": len(values),
            }
        )

    ranking = [row for row in ranking if row["metric_mean"] is not None]
    if len(ranking) < 2:
        summary["reason"] = f"No comparable values found for metric '{metric}'."
        return summary
    ranking.sort(
        key=lambda row: float(row["metric_mean"]),
        reverse=higher_better,
    )
    for index, row in enumerate(ranking, start=1):
        row["rank"] = index
        row["metric_mean"] = round(float(row["metric_mean"]), 6)

    pairwise = []
    pvalue_entries: list[tuple[int, float]] = []
    ranked_run_ids = [row["run_id"] for row in ranking]
    for left_index, run_a in enumerate(ranked_run_ids):
        for run_b in ranked_run_ids[left_index + 1:]:
            left_run = run_by_id(selected, run_a)
            right_run = run_by_id(selected, run_b)
            comparable = comparability_report(left_run, right_run)
            expected_ids = set(per_query_metric_keys(left_run))
            if set(per_query_values.get(run_a, {})) != expected_ids or set(per_query_values.get(run_b, {})) != expected_ids:
                comparable = {**comparable, "comparable": False, "issues": [*comparable["issues"], "incomplete_finite_metric_pairs"]}
            paired_info = pair_values(per_query_values.get(run_a, {}), per_query_values.get(run_b, {}))
            paired = paired_info["pairs"]
            raw_diffs = [a - b for a, b in paired]
            oriented_diffs = oriented_differences(paired, higher_better)
            mean_diff = mean(oriented_diffs)
            if mean_diff is None:
                left_mean = next(row["metric_mean"] for row in ranking if row["run_id"] == run_a)
                right_mean = next(row["metric_mean"] for row in ranking if row["run_id"] == run_b)
                raw_fallback = float(left_mean) - float(right_mean)
                mean_diff = raw_fallback if higher_better else -raw_fallback
            row = {
                "run_a": run_a,
                "run_b": run_b,
                "metric_direction": "higher is better" if higher_better else "lower is better",
                "comparable": bool(comparable["comparable"]),
                "comparability_issues": "; ".join(comparable["issues"]),
                "paired_n": len(oriented_diffs),
                "unmatched_query_count": len(paired_info["left_only"]) + len(paired_info["right_only"]),
                "excluded_query_ids": ", ".join([*paired_info["left_only"], *paired_info["right_only"]][:50]),
                "run_a_wins": sum(1 for diff in oriented_diffs if diff > 0),
                "run_b_wins": sum(1 for diff in oriented_diffs if diff < 0),
                "ties": sum(1 for diff in oriented_diffs if diff == 0),
                "mean_difference_a_minus_b": round(float(mean_diff), 6),
                "raw_mean_difference_a_minus_b": format_optional_float(mean(raw_diffs)) if raw_diffs else "",
                "effect_size_cohens_dz": format_optional_float(paired_effect_size(oriented_diffs)),
                "bootstrap_seed": bootstrap_seed,
                "bootstrap_ci_95": "",
                "wilcoxon_p": "",
                "holm_p": "",
                "test_status": "not_comparable" if not comparable["comparable"] else "computed",
            }
            if comparable["comparable"] and oriented_diffs:
                row["bootstrap_ci_95"] = format_ci(bootstrap_ci(oriented_diffs, seed=bootstrap_seed))
                wilcoxon = wilcoxon_test(oriented_diffs)
                row["wilcoxon_p"] = format_wilcoxon_p(wilcoxon)
                if wilcoxon.get("available"):
                    pvalue_entries.append((len(pairwise), float(wilcoxon["pvalue"])))
                else:
                    row["test_status"] = str(wilcoxon.get("reason") or "test_unavailable")
            pairwise.append(row)
    holm_values = holm_adjust(pvalue_entries)
    for row_index, adjusted in holm_values.items():
        pairwise[row_index]["holm_p"] = format_optional_float(adjusted)

    summary.update(
        {
            "status": "computed",
            "comparison_type": "multi_run",
            "higher_is_better": higher_better,
            "ranking": ranking,
            "pairwise": pairwise,
            "benchmark_metric_matrix": benchmark_metric_matrix,
            "metric_rankings": metric_rankings,
            "best_run_id": ranking[0]["run_id"],
            "warnings": warnings,
        }
    )
    return summary


def all_metric_pairwise_rows_for_export(
    runs: list[dict[str, Any]],
    selected_run_ids: list[str],
    base_summary: dict[str, Any],
    *,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    """Compute pairwise comparison rows for every available benchmark metric."""
    metric_names = [
        str(row.get("metric") or "")
        for row in base_summary.get("metric_rankings", [])
        if isinstance(row, dict) and str(row.get("metric") or "").strip()
    ]
    if not metric_names:
        metric_names = [str(base_summary.get("metric") or "")]
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    pvalue_entries: list[tuple[int, float]] = []
    for metric_name in metric_names:
        summary = (
            base_summary
            if metric_name == str(base_summary.get("metric") or "")
            else multi_run_comparison_summary(
                runs,
                selected_run_ids,
                metric_name,
                bootstrap_seed=bootstrap_seed,
            )
        )
        if str(summary.get("status") or "") != "computed":
            continue
        for row in summary.get("pairwise", []):
            if not isinstance(row, dict):
                continue
            key = (
                metric_name,
                str(row.get("run_a") or ""),
                str(row.get("run_b") or ""),
            )
            if key in seen:
                continue
            seen.add(key)
            output_row = {"metric": metric_name, **row}
            pvalue = numeric_or_none(output_row.get("wilcoxon_p"))
            if pvalue is not None:
                pvalue_entries.append((len(rows), pvalue))
            rows.append(output_row)
    adjusted = holm_adjust(pvalue_entries)
    for row_index, holm_p in adjusted.items():
        rows[row_index]["holm_p"] = format_optional_float(holm_p)
    return rows


def selected_benchmark_metric_names(runs: list[dict[str, Any]]) -> list[str]:
    """Return all numeric benchmark metrics available across selected runs."""
    names = set()
    for run in runs:
        for name in str(run.get("benchmark_metrics") or "").split(","):
            cleaned = name.strip()
            if cleaned and numeric_or_none(run.get(cleaned)) is not None:
                names.add(cleaned)
    if names:
        return sorted(names)
    fallback = []
    for column in [*QUALITY_COLUMNS, *OPTIONAL_METRIC_COLUMNS, "total_latency_seconds", "average_latency_seconds"]:
        if any(numeric_or_none(run.get(column)) is not None for run in runs):
            fallback.append(column)
    return fallback


def benchmark_metric_rows(runs: list[dict[str, Any]], metric_names: list[str]) -> list[dict[str, Any]]:
    """Return a paper-ready run-by-metric matrix for benchmark outputs."""
    rows = []
    for run in runs:
        row = {
            "run_id": run.get("run_id", ""),
            "dataset": run.get("dataset_id", ""),
            "mode": run.get("dataset_mode", ""),
            "technique": run.get("technique_id", ""),
            "benchmarks_checked": run.get("benchmark_id", ""),
            "benchmark_status": run.get("benchmark_status", ""),
            "status": run.get("run_status", ""),
            "full": run.get("full_experiment", ""),
            "evaluated_n": run.get("evaluated_questions", ""),
        }
        for metric_name in metric_names:
            value = numeric_or_none(run.get(metric_name))
            row[metric_name] = round(value, 6) if value is not None else None
        rows.append(row)
    return rows


def all_metric_ranking_rows(runs: list[dict[str, Any]], metric_names: list[str]) -> list[dict[str, Any]]:
    """Return the best selected run for every available benchmark metric."""
    rows = []
    for metric_name in metric_names:
        scored = [
            (str(run.get("run_id") or ""), numeric_or_none(run.get(metric_name)))
            for run in runs
        ]
        scored = [(run_id, value) for run_id, value in scored if value is not None]
        if not scored:
            continue
        higher_better = higher_is_better_metric(metric_name)
        scored.sort(key=lambda item: float(item[1]), reverse=higher_better)
        best_run_id, best_value = scored[0]
        rows.append(
            {
                "metric": metric_name,
                "direction": "higher is better" if higher_better else "lower is better",
                "best_run": best_run_id,
                "best_value": round(float(best_value), 6),
                "runs_with_metric": len(scored),
            }
        )
    return rows


def per_query_metric(run: dict[str, Any], metric: str) -> dict[str, float]:
    metrics_path = (run.get("artifacts") or {}).get("metrics.json")
    if not isinstance(metrics_path, Path):
        return {}
    payload = load_json(metrics_path)
    values = {}
    for row in payload.get("per_query", []) if isinstance(payload.get("per_query"), list) else []:
        query_id = str(row.get("query_id") or row.get("id") or "")
        value = row.get(metric)
        if query_id and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
            if query_id in values:
                raise ValueError(f"Duplicate per-query metric ID: {query_id}")
            values[query_id] = float(value)
    return values


def pair_values(left: dict[str, float], right: dict[str, float]) -> dict[str, Any]:
    left_keys = set(left)
    right_keys = set(right)
    paired_keys = sorted(left_keys & right_keys)
    return {
        "pairs": [(left[key], right[key]) for key in paired_keys],
        "paired_query_ids": paired_keys,
        "left_only": sorted(left_keys - right_keys),
        "right_only": sorted(right_keys - left_keys),
    }


def mean(values: Any) -> float | None:
    numbers = [float(value) for value in values if isinstance(value, (int, float)) and not math.isnan(float(value))]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def numeric_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def higher_is_better_metric(metric: str) -> bool:
    return not lower_is_better_metric(metric)


def lower_is_better_metric(metric: str) -> bool:
    normalized = str(metric).strip().lower()
    if normalized in LOWER_IS_BETTER_EXACT:
        return True
    return any(token in normalized for token in LOWER_IS_BETTER_TOKENS)


def format_ci(ci: dict[str, float] | None) -> str:
    if not ci:
        return ""
    return f"{ci.get('low', 0.0):.6g} to {ci.get('high', 0.0):.6g}"


def format_wilcoxon_p(result: dict[str, Any]) -> str:
    if not result.get("available"):
        return ""
    return f"{float(result.get('pvalue', 0.0)):.6g}"


def bootstrap_ci(
    diffs: list[float],
    iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, float] | None:
    if not diffs:
        return None
    rng = random.Random(int(seed))
    means = []
    for _ in range(iterations):
        sample = [rng.choice(diffs) for _ in diffs]
        means.append(sum(sample) / len(sample))
    means.sort()
    low = means[int(0.025 * len(means))]
    high = means[int(0.975 * len(means)) - 1]
    return {"low": low, "high": high}


def oriented_differences(paired: list[tuple[float, float]], higher_better: bool) -> list[float]:
    if higher_better:
        return [a - b for a, b in paired]
    return [b - a for a, b in paired]


def paired_effect_size(diffs: list[float]) -> float | None:
    if len(diffs) < 2:
        return None
    mean_diff = mean(diffs)
    if mean_diff is None:
        return None
    variance = sum((diff - mean_diff) ** 2 for diff in diffs) / (len(diffs) - 1)
    std_dev = math.sqrt(variance)
    if std_dev == 0:
        return 0.0 if mean_diff == 0 else math.copysign(math.inf, mean_diff)
    return mean_diff / std_dev


def paired_rank_biserial(diffs: list[float]) -> float | None:
    """Signed matched-pairs rank-biserial correlation; omit zeros, average ties."""
    from scipy.stats import rankdata
    if any(not math.isfinite(d) for d in diffs):
        raise ValueError("Rank-biserial effect size requires finite differences")
    nonzero = [d for d in diffs if d != 0]
    if not nonzero:
        return 0.0 if diffs else None
    ranks = rankdata([abs(d) for d in nonzero], method="average")
    positive = sum(float(rank) for rank, diff in zip(ranks, nonzero) if diff > 0)
    negative = sum(float(rank) for rank, diff in zip(ranks, nonzero) if diff < 0)
    return (positive - negative) / (positive + negative)


def holm_adjust(indexed_pvalues: list[tuple[int, float]]) -> dict[int, float]:
    if not indexed_pvalues:
        return {}
    ordered = sorted(indexed_pvalues, key=lambda item: item[1])
    total = len(ordered)
    adjusted: dict[int, float] = {}
    running_max = 0.0
    for rank, (row_index, pvalue) in enumerate(ordered, start=1):
        raw_adjusted = min(1.0, (total - rank + 1) * float(pvalue))
        running_max = max(running_max, raw_adjusted)
        adjusted[row_index] = running_max
    return adjusted


def format_optional_float(value: Any) -> str:
    number = numeric_or_none(value)
    if number is None:
        return ""
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    return f"{number:.6g}"


def run_by_id(runs: list[dict[str, Any]], run_id: str) -> dict[str, Any]:
    for run in runs:
        if str(run.get("run_id") or "") == str(run_id):
            return run
    return {}


def comparability_report(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    issues = []
    for field in COMPARABILITY_FIELDS:
        if comparable_value(left.get(field), field) != comparable_value(right.get(field), field):
            issues.append(f"{field}_mismatch")
    left_queries = set(per_query_metric_keys(left))
    right_queries = set(per_query_metric_keys(right))
    if left_queries != right_queries:
        issues.append("evaluated_query_ids_mismatch")
    return {
        "comparable": not issues,
        "issues": issues,
        "left_only_query_ids": sorted(left_queries - right_queries),
        "right_only_query_ids": sorted(right_queries - left_queries),
    }


def comparability_warnings(runs: list[dict[str, Any]]) -> list[str]:
    warnings = []
    for field in COMPARABILITY_FIELDS:
        values = {comparable_value(run.get(field), field) for run in runs}
        if len(values) > 1:
            warnings.append(f"Selected runs differ on {field}; ranking is exploratory for that factor.")
    query_sets = {tuple(per_query_metric_keys(run)) for run in runs}
    if len(query_sets) > 1:
        warnings.append("Selected runs evaluated different query IDs; paired statistical tests are disabled for non-matching pairs.")
    return warnings


def per_query_metric_keys(run: dict[str, Any]) -> list[str]:
    metrics_path = (run.get("artifacts") or {}).get("metrics.json")
    if not isinstance(metrics_path, Path):
        return []
    payload = load_json(metrics_path)
    keys = []
    for row in payload.get("per_query", []) if isinstance(payload.get("per_query"), list) else []:
        query_id = str(row.get("query_id") or row.get("id") or "")
        if query_id:
            keys.append(query_id)
    return sorted(set(keys))


def comparable_value(value: Any, field: str) -> str:
    if field in {"benchmark_id", "computed_benchmarks", "benchmark_metrics"}:
        return ",".join(sorted(split_csv_values(value)))
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value or "").strip()


def split_csv_values(value: Any) -> list[str]:
    return [part.strip() for part in str(value or "").split(",") if part.strip()]


def wilcoxon_test(diffs: list[float]) -> dict[str, Any]:
    try:
        from scipy.stats import wilcoxon
    except Exception:
        return {"available": False, "reason": "scipy is not installed."}
    nonzero = [diff for diff in diffs if diff != 0]
    if not nonzero:
        return {"available": False, "reason": "All paired differences are zero."}
    try:
        result = wilcoxon(nonzero, zero_method="wilcox", correction=False, alternative="two-sided", method="auto")
    except Exception as exc:
        return {"available": False, "reason": str(exc)}
    return {"available": True, "statistic": float(result.statistic), "pvalue": float(result.pvalue),
            "zero_method": "wilcox", "alternative": "two-sided", "method": "auto", "correction": False,
            "nonzero_pairs": len(nonzero), "zero_pairs": len(diffs) - len(nonzero)}


def paper_summary_markdown(leaderboard: pd.DataFrame, stats: dict[str, Any], plot_paths: list[str]) -> str:
    ranking = stats.get("ranking", [])
    pairwise = stats.get("pairwise", [])
    benchmark_matrix = stats.get("benchmark_metric_matrix", [])
    metric_rankings = stats.get("metric_rankings", [])
    warnings = [str(item) for item in stats.get("warnings", []) if item]
    readiness = paper_readiness_rows(leaderboard)
    validity = metric_validity_table(leaderboard).to_dict("records")
    lines = [
        "# Paper Results Summary",
        "",
        f"Generated rows: {len(leaderboard)}",
        f"Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Paper Readiness",
        "",
    ]
    lines.extend(markdown_table(readiness, ("check", "status", "detail")))
    lines.extend(
        [
            "",
            "## Reproducibility Metadata",
            "",
            "Use `reproducibility_metadata.csv` or `reproducibility_metadata.tex` for the methods appendix.",
            "",
        ]
    )
    if validity:
        lines.extend(["## Metric Validity Notes", ""])
        lines.extend(markdown_table(validity, ("metric", "direction", "paper_use_note")))
        lines.append("")
    lines.extend([
        "## Comparison",
        "",
        f"Metric: `{stats.get('metric', '')}`",
        f"Status: `{stats.get('status', '')}`",
        f"Best run: `{stats.get('best_run_id', '')}`",
        f"Bootstrap seed: `{stats.get('bootstrap_seed', '')}`",
        "",
    ])
    if warnings:
        lines.extend(["### Comparability Warnings", ""])
        lines.extend(f"- {warning}" for warning in warnings)
        lines.append("")
    if benchmark_matrix:
        lines.extend(["### All Benchmark Metrics", ""])
        lines.extend(markdown_table(benchmark_matrix, tuple(benchmark_matrix[0].keys())))
        lines.append("")
    if metric_rankings:
        lines.extend(["### Best Run By Metric", ""])
        lines.extend(markdown_table(metric_rankings, tuple(metric_rankings[0].keys())))
        lines.append("")
    if ranking:
        lines.extend(["### Selected Metric Ranking", ""])
        lines.extend(markdown_table(ranking, tuple(ranking[0].keys())))
        lines.append("")
        lines.extend(
            [
                "## Results Narrative Scaffold",
                "",
                f"- Primary metric: `{stats.get('metric', '')}`.",
                f"- Best selected run on the primary metric: `{stats.get('best_run_id', '')}`.",
                "- Report this as a controlled comparison only if the paper-readiness checks above are `pass` or explicitly discussed.",
                "- When any run is incomplete, state the evaluated query count and avoid claiming full-dataset superiority.",
                "- When generators, datasets, benchmark sets, or evaluated N differ, frame the table as an exploratory leaderboard rather than a strict ablation.",
                "",
            ]
        )
    if pairwise:
        lines.extend(["### Pairwise Comparisons", ""])
        lines.extend(markdown_table(pairwise, tuple(pairwise[0].keys())))
        lines.append("")
    if not ranking and stats.get("reason"):
        lines.extend([str(stats.get("reason")), ""])
    lines.extend(["## Plots", ""])
    lines.extend(f"- `{Path(path).name}`" for path in plot_paths) if plot_paths else lines.append("- Plots unavailable.")
    return "\n".join(lines) + "\n"


def zip_directory(source_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in source_dir.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(source_dir.parent))
