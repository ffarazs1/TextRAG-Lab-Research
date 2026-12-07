"""Batch dataset preparation CLI for TextRAG-Lab."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from textrag_lab.datasets.hotpotqa import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as HOTPOTQA_DEFAULT_SAMPLE_SIZE,
    prepare_hotpotqa,
)
from textrag_lab.datasets.triviaqa import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as TRIVIAQA_DEFAULT_SAMPLE_SIZE,
    prepare_triviaqa,
)
from textrag_lab.datasets.kilt import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as KILT_DEFAULT_SAMPLE_SIZE,
    prepare_kilt,
)
from textrag_lab.datasets.twowiki import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as TWOWIKI_DEFAULT_SAMPLE_SIZE,
    prepare_twowiki,
)
from textrag_lab.datasets.musique import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as MUSIQUE_DEFAULT_SAMPLE_SIZE,
    prepare_musique,
)
from textrag_lab.datasets.arc_easy import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as ARC_EASY_DEFAULT_SAMPLE_SIZE,
    prepare_arc_easy,
)
from textrag_lab.datasets.arc_challenge import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as ARC_CHALLENGE_DEFAULT_SAMPLE_SIZE,
    prepare_arc_challenge,
)
from textrag_lab.datasets.beir_scifact import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as BEIR_SCIFACT_DEFAULT_SAMPLE_SIZE,
    prepare_beir_scifact,
)
from textrag_lab.datasets.openbookqa import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as OPENBOOKQA_DEFAULT_SAMPLE_SIZE,
    prepare_openbookqa,
)
from textrag_lab.datasets.medmcqa import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as MEDMCQA_DEFAULT_SAMPLE_SIZE,
    prepare_medmcqa,
)
from textrag_lab.datasets.bioasq import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as BIOASQ_DEFAULT_SAMPLE_SIZE,
    prepare_bioasq,
)
from textrag_lab.datasets.medqa import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as MEDQA_DEFAULT_SAMPLE_SIZE,
    prepare_medqa,
)
from textrag_lab.datasets.nq_open import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as NQ_OPEN_DEFAULT_SAMPLE_SIZE,
    prepare_nq_open,
)
from textrag_lab.datasets.pubmedqa import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as PUBMEDQA_DEFAULT_SAMPLE_SIZE,
    prepare_pubmedqa,
)
from textrag_lab.datasets.scifact import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as SCIFACT_DEFAULT_SAMPLE_SIZE,
    prepare_scifact,
)
from textrag_lab.datasets.sciq import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as SCIQ_DEFAULT_SAMPLE_SIZE,
    prepare_sciq,
)
from textrag_lab.datasets.fever import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as FEVER_DEFAULT_SAMPLE_SIZE,
    prepare_fever,
)
from textrag_lab.datasets.ragtruth import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as RAGTRUTH_DEFAULT_SAMPLE_SIZE,
    prepare_ragtruth,
)
from textrag_lab.datasets.legalbench_rag import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as LEGALBENCH_RAG_DEFAULT_SAMPLE_SIZE,
    prepare_legalbench_rag,
)
from textrag_lab.datasets.cuad import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as CUAD_DEFAULT_SAMPLE_SIZE,
    prepare_cuad,
)
from textrag_lab.datasets.contractnli import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as CONTRACTNLI_DEFAULT_SAMPLE_SIZE,
    prepare_contractnli,
)
from textrag_lab.datasets.qasper import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as QASPER_DEFAULT_SAMPLE_SIZE,
    prepare_qasper,
)
from textrag_lab.datasets.narrativeqa import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as NARRATIVEQA_DEFAULT_SAMPLE_SIZE,
    prepare_narrativeqa,
)
from textrag_lab.datasets.govreport import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as GOVREPORT_DEFAULT_SAMPLE_SIZE,
    prepare_govreport,
)
from textrag_lab.datasets.beir_nfcorpus import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as BEIR_NFCORPUS_DEFAULT_SAMPLE_SIZE,
    prepare_beir_nfcorpus,
)
from textrag_lab.datasets.beir_fiqa import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as BEIR_FIQA_DEFAULT_SAMPLE_SIZE,
    prepare_beir_fiqa,
)
from textrag_lab.datasets.beir_arguana import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as BEIR_ARGUANA_DEFAULT_SAMPLE_SIZE,
    prepare_beir_arguana,
)
from textrag_lab.datasets.beir_trec_covid import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as BEIR_TREC_COVID_DEFAULT_SAMPLE_SIZE,
    prepare_beir_trec_covid,
)
from textrag_lab.datasets.squad import (  # noqa: E402
    DEFAULT_SAMPLE_SIZE as SQUAD_DEFAULT_SAMPLE_SIZE,
    DatasetPreparationError,
    prepare_squad,
)
from textrag_lab.datasets.status import processed_paths_for_mode, update_dataset_status  # noqa: E402
from textrag_lab.datasets.toyrag_demo import prepare_toyrag_demo  # noqa: E402
from textrag_lab.graph.text_graph_builder import build_text_graph, get_graph_path  # noqa: E402
from textrag_lab.hierarchy.raptor_builder import (  # noqa: E402
    build_raptor_hierarchy,
    get_raptor_hierarchy_path,
)
from textrag_lab.preprocessing.chunker import (  # noqa: E402
    ChunkingError,
    create_chunks,
    chunk_matches_corpus,
    get_chunk_path,
)
from textrag_lab.fingerprints import file_fingerprint  # noqa: E402
from textrag_lab.retrieval.bm25_retriever import (  # noqa: E402
    RetrieverError,
    build_or_load_bm25_index,
    bm25_matches_chunks,
    get_bm25_index_path,
)
from textrag_lab.retrieval.dense_retriever import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL,
    build_or_load_faiss_index,
    faiss_matches_chunks,
    get_faiss_index_paths,
)


IMPLEMENTED_PREPARERS: dict[str, tuple[int | None, Callable[..., dict[str, Any]]]] = {
    "squad": (SQUAD_DEFAULT_SAMPLE_SIZE, prepare_squad),
    "hotpotqa": (HOTPOTQA_DEFAULT_SAMPLE_SIZE, prepare_hotpotqa),
    "nq_open": (NQ_OPEN_DEFAULT_SAMPLE_SIZE, prepare_nq_open),
    "triviaqa": (TRIVIAQA_DEFAULT_SAMPLE_SIZE, prepare_triviaqa),
    "kilt": (KILT_DEFAULT_SAMPLE_SIZE, prepare_kilt),
    "twowiki": (TWOWIKI_DEFAULT_SAMPLE_SIZE, prepare_twowiki),
    "musique": (MUSIQUE_DEFAULT_SAMPLE_SIZE, prepare_musique),
    "openbookqa": (OPENBOOKQA_DEFAULT_SAMPLE_SIZE, prepare_openbookqa),
    "arc_easy": (ARC_EASY_DEFAULT_SAMPLE_SIZE, prepare_arc_easy),
    "arc_challenge": (ARC_CHALLENGE_DEFAULT_SAMPLE_SIZE, prepare_arc_challenge),
    "medmcqa": (MEDMCQA_DEFAULT_SAMPLE_SIZE, prepare_medmcqa),
    "bioasq": (BIOASQ_DEFAULT_SAMPLE_SIZE, prepare_bioasq),
    "medqa": (MEDQA_DEFAULT_SAMPLE_SIZE, prepare_medqa),
    "sciq": (SCIQ_DEFAULT_SAMPLE_SIZE, prepare_sciq),
    "scifact": (SCIFACT_DEFAULT_SAMPLE_SIZE, prepare_scifact),
    "fever": (FEVER_DEFAULT_SAMPLE_SIZE, prepare_fever),
    "ragtruth": (RAGTRUTH_DEFAULT_SAMPLE_SIZE, prepare_ragtruth),
    "legalbench_rag": (LEGALBENCH_RAG_DEFAULT_SAMPLE_SIZE, prepare_legalbench_rag),
    "cuad": (CUAD_DEFAULT_SAMPLE_SIZE, prepare_cuad),
    "contractnli": (CONTRACTNLI_DEFAULT_SAMPLE_SIZE, prepare_contractnli),
    "qasper": (QASPER_DEFAULT_SAMPLE_SIZE, prepare_qasper),
    "narrativeqa": (NARRATIVEQA_DEFAULT_SAMPLE_SIZE, prepare_narrativeqa),
    "govreport": (GOVREPORT_DEFAULT_SAMPLE_SIZE, prepare_govreport),
    "beir_nfcorpus": (BEIR_NFCORPUS_DEFAULT_SAMPLE_SIZE, prepare_beir_nfcorpus),
    "beir_fiqa": (BEIR_FIQA_DEFAULT_SAMPLE_SIZE, prepare_beir_fiqa),
    "beir_arguana": (BEIR_ARGUANA_DEFAULT_SAMPLE_SIZE, prepare_beir_arguana),
    "beir_trec_covid": (BEIR_TREC_COVID_DEFAULT_SAMPLE_SIZE, prepare_beir_trec_covid),
    "pubmedqa": (PUBMEDQA_DEFAULT_SAMPLE_SIZE, prepare_pubmedqa),
    "beir_scifact": (BEIR_SCIFACT_DEFAULT_SAMPLE_SIZE, prepare_beir_scifact),
}
DATASET_ALIASES = {
    "squad_mini": "squad",
    "hotpotqa_mini": "hotpotqa",
    "nq_open_mini": "nq_open",
    "triviaqa_mini": "triviaqa",
    "kilt_mini": "kilt",
    "twowiki": "twowiki",
    "twowiki_mini": "twowiki",
    "2wiki": "twowiki",
    "2wikimultihopqa": "twowiki",
    "2wiki_multihop_qa": "twowiki",
    "2wiki-multihop-qa": "twowiki",
    "2wikimultihop": "twowiki",
    "musique_mini": "musique",
    "openbookqa_mini": "openbookqa",
    "arc_easy_mini": "arc_easy",
    "arc_challenge_mini": "arc_challenge",
    "medmcqa_mini": "medmcqa",
    "bioasq_mini": "bioasq",
    "medqa_mini": "medqa",
    "sciq_mini": "sciq",
    "scifact_mini": "scifact",
    "fever_mini": "fever",
    "ragtruth_mini": "ragtruth",
    "legalbench_rag_mini": "legalbench_rag",
    "pubmedqa_mini": "pubmedqa",
    "beir_scifact_mini": "beir_scifact",
}
PROCESSED_FILES = ("corpus.jsonl", "queries.jsonl", "qrels.tsv")


def main() -> int:
    """Run the dataset preparation command."""
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    registry = load_dataset_registry(project_root)
    settings = load_settings(project_root)
    apply_setting_defaults(args, settings)

    selected_entries = resolve_datasets(registry, args.datasets)
    selected_entries = apply_dataset_batch(selected_entries, args)
    if args.mode == "full":
        run_full_mode_preflight(project_root, selected_entries, args)

    log_started_at = utc_now()
    print(f"Preparing {len(selected_entries)} dataset(s). Mode={args.mode}.")
    if args.dry_run:
        print("Dry run: no files will be written.")

    reports = []
    for entry in selected_entries:
        report = run_dataset_pipeline(project_root, entry, args)
        reports.append(report)
        print(format_report_line(report))
        if report["status"] == "failed" and args.stop_on_error:
            break

    print_summary_table(reports)

    global_log = {
        "build_start_time": log_started_at,
        "build_end_time": utc_now(),
        "project_root": str(project_root),
        "arguments": vars(args),
        "reports": reports,
    }
    if not args.dry_run:
        log_path = write_global_log(project_root, global_log)
        print(f"Global log: {log_path}")

    failed = [report for report in reports if report["status"] == "failed"]
    return 1 if failed else 0


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare TextRAG-Lab datasets end to end.",
    )
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset ids or 'all'.")
    parser.add_argument("--mode", choices=("demo", "mini", "small", "full"), default="mini")
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-chunk", action="store_true")
    parser.add_argument("--skip-bm25", action="store_true")
    parser.add_argument("--skip-faiss", action="store_true")
    parser.add_argument("--skip-graph", action="store_true")
    parser.add_argument("--skip-raptor", action="store_true")
    parser.add_argument("--chunk", action="store_true", help="Run chunking stage.")
    parser.add_argument("--bm25", action="store_true", help="Run BM25 stage.")
    parser.add_argument("--faiss", action="store_true", help="Run FAISS stage.")
    parser.add_argument("--graph", action="store_true", help="Build Text Graph index after chunking.")
    parser.add_argument("--raptor", action="store_true", help="Build RAPTOR hierarchy after chunking.")
    parser.add_argument("--max-terms-per-chunk", type=int, default=20)
    parser.add_argument("--max-chunk-edges", type=int, default=10)
    parser.add_argument(
        "--raptor-grouping-mode",
        choices=("sequential_grouping", "embedding_grouping"),
        default="sequential_grouping",
    )
    parser.add_argument(
        "--raptor-summary-mode",
        choices=("extractive", "mock_summary", "generator_summary"),
        default="extractive",
    )
    parser.add_argument("--raptor-group-size", type=int, default=5)
    parser.add_argument("--raptor-max-levels", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Prepare only one batch of resolved datasets, for example 5 at a time.",
    )
    parser.add_argument(
        "--batch-index",
        type=int,
        default=1,
        help="One-based batch number to run when --batch-size is set.",
    )
    parser.add_argument(
        "--confirm-full",
        action="store_true",
        help="Ask for full-mode and full-mode FAISS confirmation prompts.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Compatibility flag; confirmations are disabled by default.",
    )
    parser.add_argument(
        "--no-faiss-full-safety",
        action="store_true",
        help="Compatibility flag; full-mode FAISS confirmations are disabled by default.",
    )
    parser.add_argument("--include-coming-soon", action="store_true")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    return parser.parse_args()


def load_dataset_registry(project_root: Path) -> list[dict[str, Any]]:
    """Load registry/datasets.yaml."""
    registry_path = project_root / "registry" / "datasets.yaml"
    data = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    datasets = data.get("datasets", []) if isinstance(data, dict) else []
    return [entry for entry in datasets if isinstance(entry, dict)]


def load_settings(project_root: Path) -> dict[str, Any]:
    """Load user settings if present."""
    settings_path = project_root / "configs" / "user_settings.yaml"
    if not settings_path.exists():
        return {}
    data = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def apply_setting_defaults(args: argparse.Namespace, settings: dict[str, Any]) -> None:
    """Fill CLI defaults from settings or built-ins."""
    if args.chunk_size is None:
        args.chunk_size = int(settings.get("default_chunk_size", 300))
    if args.overlap is None:
        args.overlap = int(settings.get("default_overlap", 50))
    if args.embedding_model is None:
        args.embedding_model = str(
            settings.get("default_embedding_model", DEFAULT_EMBEDDING_MODEL)
        )


def resolve_datasets(
    registry: list[dict[str, Any]],
    requested: list[str],
) -> list[dict[str, Any]]:
    """Resolve dataset ids from CLI input."""
    by_id = {
        str(entry.get("dataset_id") or entry.get("id")): entry
        for entry in registry
        if entry.get("dataset_id") or entry.get("id")
    }
    if requested == ["all"]:
        return list(by_id.values())

    resolved = []
    for dataset_id in requested:
        resolved_id = DATASET_ALIASES.get(normalize_dataset_alias(dataset_id), dataset_id)
        if resolved_id not in by_id:
            resolved.append(
                {
                    "dataset_id": dataset_id,
                    "display_name": dataset_id,
                    "status": "unknown",
                    "notes": "Dataset id is not in registry/datasets.yaml.",
                }
            )
        else:
            resolved.append(by_id[resolved_id])
    return resolved


def normalize_dataset_alias(dataset_id: str) -> str:
    """Normalize CLI dataset aliases for forgiving dataset id lookup."""
    return dataset_id.strip().lower()


def apply_dataset_batch(
    selected_entries: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Return only the requested dataset batch when batching is enabled."""
    if args.batch_size is None:
        return selected_entries
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be greater than 0.")
    if args.batch_index <= 0:
        raise SystemExit("--batch-index must be greater than 0.")

    batchable_entries = selected_entries
    if args.datasets == ["all"]:
        batchable_entries = [
            entry for entry in selected_entries if not should_skip_catalog_entry(entry, args)
        ]

    start = (args.batch_index - 1) * args.batch_size
    end = start + args.batch_size
    batch = batchable_entries[start:end]
    total_batches = (len(batchable_entries) + args.batch_size - 1) // args.batch_size
    print(
        f"Dataset batch: {args.batch_index}/{total_batches} "
        f"(items {start + 1}-{min(end, len(batchable_entries))} "
        f"of {len(batchable_entries)} runnable datasets)."
    )
    if not batch:
        raise SystemExit(
            f"--batch-index {args.batch_index} is outside the available "
            f"{total_batches} batch(es)."
        )
    return batch


def run_full_mode_preflight(
    project_root: Path,
    selected_entries: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    """Print full-mode safety estimates and request confirmation."""
    examples = estimate_full_examples(selected_entries)
    datasets_size = directory_size(project_root / "datasets")
    chunks_size = directory_size(project_root / "chunks")
    indexes_size = directory_size(project_root / "indexes")
    stage_plan = plan_stages(args)
    print("Full mode preflight")
    print(f"  Selected datasets: {len(selected_entries)}")
    print(f"  Expected examples: {examples}")
    print(f"  Existing datasets/: {format_bytes(datasets_size)}")
    print(f"  Existing chunks/: {format_bytes(chunks_size)}")
    print(f"  Existing indexes/: {format_bytes(indexes_size)}")
    if "faiss" in stage_plan:
        print("  FAISS warning: dense embeddings and metadata can require large storage.")
    if not args.confirm_full:
        print("  Running unattended: confirmation prompts are disabled by default.")
    if args.dry_run or args.yes or not args.confirm_full:
        return
    response = input(
        "You selected full mode. This may take significant time and disk space. Continue? [y/N] "
    ).strip().lower()
    if response not in {"y", "yes"}:
        raise SystemExit("Full-mode preparation cancelled by user.")


def estimate_full_examples(selected_entries: list[dict[str, Any]]) -> str:
    """Return a rough example-count estimate if registry data is available."""
    estimates = []
    for entry in selected_entries:
        dataset_id = str(entry.get("dataset_id") or entry.get("id"))
        candidates = (
            entry.get("full_sample_size"),
            entry.get("full_size"),
            entry.get("expected_examples"),
            entry.get("default_sample_size"),
        )
        value = next((candidate for candidate in candidates if candidate), None)
        if value is None:
            estimates.append(f"{dataset_id}: unknown")
        elif str(value).isdigit():
            estimates.append(f"{dataset_id}: at least {value}")
        else:
            estimates.append(f"{dataset_id}: {value}")
    return "; ".join(estimates) if estimates else "unknown"


def directory_size(path: Path) -> int:
    """Return recursive directory size, ignoring unreadable files."""
    if not path.exists():
        return 0
    total = 0
    for file_path in path.rglob("*"):
        try:
            if file_path.is_file():
                total += file_path.stat().st_size
        except OSError:
            continue
    return total


def format_bytes(size: int) -> str:
    """Format bytes for console output."""
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} TB"


def run_dataset_pipeline(
    project_root: Path,
    entry: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run the end-to-end preparation pipeline for one dataset."""
    started_perf = perf_counter()
    started_at = utc_now()
    dataset_id = str(entry.get("dataset_id") or entry.get("id"))
    report = base_report(dataset_id, args, started_at)
    try:
        print(f"\nDataset: {dataset_id}")
        if should_skip_catalog_entry(entry, args):
            print(f"  Skipping: {skip_reason(entry)}")
            report.update(
                status="skipped",
                errors=[skip_reason(entry)],
                build_end_time=utc_now(),
            )
            report["duration_seconds"] = perf_counter() - started_perf
            write_report_if_needed(project_root, dataset_id, report, args.dry_run)
            return report

        paths = processed_paths(project_root, dataset_id, str(args.mode))
        stage_plan = plan_stages(args)
        report["stages"] = stage_plan
        if args.dry_run:
            print(f"  Planned stages: {', '.join(stage_plan)}")
            report.update(
                status="skipped",
                errors=[f"Dry run only. Planned stages: {', '.join(stage_plan)}"],
            )
            fill_existing_counts(paths, report)
            return finish_report(project_root, dataset_id, report, started_perf, args.dry_run)

        if "prepare" in stage_plan:
            print("  Stage: prepare/download/process")
            stage_started = perf_counter()
            prepare_dataset(project_root, dataset_id, entry, args)
            elapsed = perf_counter() - stage_started
            report["download_seconds"] = elapsed
            report["processing_seconds"] = elapsed
            print(f"    Done in {format_duration(elapsed)}.")
        else:
            print("  Stage: prepare/download/process skipped")

        print("  Stage: validate processed files")
        validate_processed_files(paths)
        fill_existing_counts(paths, report)
        report["corpus_fingerprint"] = file_fingerprint(paths["corpus"])
        print(
            "    Found "
            f"corpus={report['corpus_rows']} queries={report['query_rows']} "
            f"qrels={report['qrels_rows']}."
        )

        chunk_path = get_chunk_path(
            project_root / "chunks",
            dataset_id,
            int(args.chunk_size),
            int(args.overlap),
            str(args.mode),
        )
        if "chunk" in stage_plan:
            print("  Stage: chunk")
            stage_started = perf_counter()
            remove_for_force(chunk_path, project_root, args.force)
            chunk_result = create_chunks(
                corpus_path=paths["corpus"],
                chunks_dir=project_root / "chunks",
                datasets_dir=project_root / "datasets",
                dataset_id=dataset_id,
                chunk_size=int(args.chunk_size),
                overlap=int(args.overlap),
                mode=str(args.mode),
            )
            report["chunking_seconds"] = perf_counter() - stage_started
            report["chunk_count"] = int(chunk_result["chunk_count"])
            report["chunk_fingerprint"] = str(chunk_result["chunk_fingerprint"])
            chunk_action = "Created/rebuilt" if chunk_result.get("created") else "Reused"
            print(
                f"    {chunk_action} chunks={report['chunk_count']} in "
                f"{format_duration(report['chunking_seconds'])}."
            )
        elif chunk_path.exists():
            print("  Stage: chunk skipped, using existing chunk file")
            report["chunk_count"] = count_jsonl(chunk_path)
            report["chunk_fingerprint"] = file_fingerprint(chunk_path)
        else:
            print("  Stage: chunk skipped")

        if "bm25" in stage_plan:
            print("  Stage: BM25 index")
            stage_started = perf_counter()
            bm25_path = get_bm25_index_path(project_root / "indexes", dataset_id, chunk_path, str(args.mode))
            remove_for_force(bm25_path, project_root, args.force)
            bm25_result = build_or_load_bm25_index(
                chunk_path=chunk_path,
                indexes_dir=project_root / "indexes",
                datasets_dir=project_root / "datasets",
                dataset_id=dataset_id,
                mode=str(args.mode),
            )
            report["bm25_seconds"] = perf_counter() - stage_started
            report["bm25_index_path"] = str(bm25_result.get("path") or bm25_path)
            bm25_action = "Created/rebuilt" if bm25_result.get("created") else "Reused"
            print(f"    {bm25_action} in {format_duration(report['bm25_seconds'])}.")
        else:
            print("  Stage: BM25 skipped")
            report["bm25_index_path"] = str(
                get_bm25_index_path(project_root / "indexes", dataset_id, chunk_path, str(args.mode))
            )

        if "faiss" in stage_plan:
            print("  Stage: FAISS index")
            confirm_full_faiss_if_needed(args, dataset_id)
            stage_started = perf_counter()
            faiss_paths = get_faiss_index_paths(
                project_root / "indexes",
                dataset_id,
                chunk_path,
                str(args.embedding_model),
                str(args.mode),
            )
            remove_for_force(faiss_paths["index"], project_root, args.force)
            remove_for_force(faiss_paths["metadata"], project_root, args.force)
            faiss_result = build_or_load_faiss_index(
                chunk_path=chunk_path,
                indexes_dir=project_root / "indexes",
                datasets_dir=project_root / "datasets",
                dataset_id=dataset_id,
                model_name=str(args.embedding_model),
                batch_size=int(args.embedding_batch_size),
                mode=str(args.mode),
            )
            report["faiss_seconds"] = perf_counter() - stage_started
            report["faiss_index_path"] = str(faiss_result.get("index_path"))
            report["chunk_count"] = int(faiss_result.get("chunk_count") or report["chunk_count"] or 0)
            faiss_action = "Created/rebuilt" if faiss_result.get("created") else "Reused"
            print(f"    {faiss_action} in {format_duration(report['faiss_seconds'])}.")
        else:
            print("  Stage: FAISS skipped")
            faiss_paths = get_faiss_index_paths(
                project_root / "indexes",
                dataset_id,
                chunk_path,
                str(args.embedding_model),
                str(args.mode),
            )
            report["faiss_index_path"] = str(faiss_paths["index"])

        graph_path = get_graph_path(dataset_id, int(args.chunk_size), int(args.overlap), project_root, str(args.mode))
        if "graph" in stage_plan:
            print("  Stage: Text graph index")
            stage_started = perf_counter()
            remove_for_force(graph_path, project_root, args.force)
            graph_result = build_text_graph(
                dataset_id=dataset_id,
                chunk_size=int(args.chunk_size),
                overlap=int(args.overlap),
                max_terms_per_chunk=int(args.max_terms_per_chunk),
                max_chunk_edges=int(args.max_chunk_edges),
                project_root=project_root,
                mode=str(args.mode),
            )
            report["graph_seconds"] = perf_counter() - stage_started
            report["graph_index_path"] = str(graph_result["path"])
            report["graph_node_count"] = int(graph_result["node_count"])
            report["graph_edge_count"] = int(graph_result["edge_count"])
            print(
                f"    Nodes={report['graph_node_count']} edges={report['graph_edge_count']} "
                f"in {format_duration(report['graph_seconds'])}."
            )
        else:
            print("  Stage: Text graph skipped")
            report["graph_index_path"] = str(graph_path)

        raptor_path = get_raptor_hierarchy_path(
            dataset_id,
            int(args.chunk_size),
            int(args.overlap),
            project_root,
            str(args.mode),
        )
        if "raptor" in stage_plan:
            print("  Stage: RAPTOR hierarchy")
            stage_started = perf_counter()
            remove_for_force(raptor_path, project_root, args.force)
            raptor_result = build_raptor_hierarchy(
                dataset_id=dataset_id,
                chunk_size=int(args.chunk_size),
                overlap=int(args.overlap),
                grouping_mode=str(args.raptor_grouping_mode),
                summary_mode=str(args.raptor_summary_mode),
                group_size=int(args.raptor_group_size),
                max_levels=int(args.raptor_max_levels),
                project_root=project_root,
                mode=str(args.mode),
            )
            report["raptor_seconds"] = perf_counter() - stage_started
            report["raptor_hierarchy_path"] = str(raptor_result["path"])
            report["raptor_node_count"] = int(raptor_result["node_count"])
            report["raptor_edge_count"] = int(raptor_result["edge_count"])
            report["raptor_hierarchy_levels"] = int(raptor_result["hierarchy_levels"])
            print(
                f"    Nodes={report['raptor_node_count']} "
                f"edges={report['raptor_edge_count']} "
                f"levels={report['raptor_hierarchy_levels']} "
                f"in {format_duration(report['raptor_seconds'])}."
            )
        else:
            print("  Stage: RAPTOR hierarchy skipped")
            report["raptor_hierarchy_path"] = str(raptor_path)

        update_dataset_status(
            project_root / "datasets",
            dataset_id,
            downloaded=True,
            processed=True,
            mode=str(args.mode),
            chunks_created=chunk_matches_corpus(chunk_path, paths["corpus"]),
            bm25_index_created=bm25_matches_chunks(Path(report["bm25_index_path"]), chunk_path),
            faiss_index_created=faiss_matches_chunks(
                Path(report["faiss_index_path"]),
                get_faiss_index_paths(
                    project_root / "indexes", dataset_id, chunk_path, str(args.embedding_model), str(args.mode)
                )["metadata"],
                chunk_path,
            ),
            chunk_size=int(args.chunk_size),
            overlap=int(args.overlap),
            embedding_model=str(args.embedding_model),
            sample_size=int(report["sample_size"]) if report.get("sample_size") is not None else None,
            corpus_rows=int(report.get("corpus_rows") or 0),
            query_rows=int(report.get("query_rows") or 0),
            qrels_rows=int(report.get("qrels_rows") or 0),
            corpus_fingerprint=str(report.get("corpus_fingerprint") or ""),
            chunk_fingerprint=str(report.get("chunk_fingerprint") or ""),
            chunk_count=int(report.get("chunk_count") or 0),
            last_prepared_at=utc_now(),
        )
        report["status"] = "success"
        print(f"  Result: success in {format_duration(perf_counter() - started_perf)}.")
    except Exception as exc:  # noqa: BLE001 - report and continue unless stop-on-error.
        report["status"] = "failed"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        print(f"  Result: failed ({type(exc).__name__}: {exc})")

    return finish_report(project_root, dataset_id, report, started_perf, args.dry_run)


def base_report(dataset_id: str, args: argparse.Namespace, started_at: str) -> dict[str, Any]:
    """Create a build report skeleton."""
    return {
        "dataset_id": dataset_id,
        "mode": args.mode,
        "sample_size": args.sample_size,
        "corpus_rows": 0,
        "query_rows": 0,
        "qrels_rows": 0,
        "chunk_size": int(args.chunk_size),
        "overlap": int(args.overlap),
        "chunk_count": 0,
        "corpus_fingerprint": "",
        "chunk_fingerprint": "",
        "bm25_index_path": "",
        "faiss_index_path": "",
        "graph_index_path": "",
        "raptor_hierarchy_path": "",
        "embedding_model": str(args.embedding_model),
        "embedding_batch_size": int(args.embedding_batch_size),
        "build_start_time": started_at,
        "build_end_time": "",
        "duration_seconds": 0.0,
        "download_seconds": 0.0,
        "processing_seconds": 0.0,
        "chunking_seconds": 0.0,
        "bm25_seconds": 0.0,
        "faiss_seconds": 0.0,
        "graph_seconds": 0.0,
        "graph_node_count": 0,
        "graph_edge_count": 0,
        "raptor_seconds": 0.0,
        "raptor_node_count": 0,
        "raptor_edge_count": 0,
        "raptor_hierarchy_levels": 0,
        "status": "failed",
        "errors": [],
    }


def should_skip_catalog_entry(entry: dict[str, Any], args: argparse.Namespace) -> bool:
    """Return whether a registry entry should be skipped."""
    if entry.get("status") != "implemented":
        return True
    dataset_id = str(entry.get("dataset_id") or entry.get("id"))
    if dataset_id not in IMPLEMENTED_PREPARERS and dataset_id != "toyrag_demo":
        return True
    modes = entry.get("modes") or []
    return bool(modes and args.mode not in modes and not (dataset_id == "toyrag_demo" and args.mode == "mini"))


def skip_reason(entry: dict[str, Any]) -> str:
    """Return a clean skip reason for catalog-only datasets."""
    dataset_id = str(entry.get("dataset_id") or entry.get("id"))
    status = str(entry.get("status") or "unknown")
    if status != "implemented":
        return f"{dataset_id} is cataloged as {status}; downloader is not implemented yet."
    return f"{dataset_id} cannot be prepared in the requested mode or has no preparer."


def plan_stages(args: argparse.Namespace) -> list[str]:
    """Return ordered stages for this invocation."""
    selected_asset_flags = args.chunk or args.bm25 or args.faiss or args.graph or args.raptor
    stages = []
    if not args.skip_download:
        stages.append("prepare")
    if selected_asset_flags:
        if args.chunk and not args.skip_chunk:
            stages.append("chunk")
        if args.bm25 and not args.skip_bm25:
            stages.append("bm25")
        if args.faiss and not args.skip_faiss:
            stages.append("faiss")
        if args.graph and not args.skip_graph:
            stages.append("graph")
        if args.raptor and not args.skip_raptor:
            stages.append("raptor")
        return stages
    if not args.skip_chunk:
        stages.append("chunk")
    if not args.skip_bm25:
        stages.append("bm25")
    if not args.skip_faiss:
        stages.append("faiss")
    if args.graph and not args.skip_graph:
        stages.append("graph")
    if args.raptor and not args.skip_raptor:
        stages.append("raptor")
    return stages


def prepare_dataset(
    project_root: Path,
    dataset_id: str,
    entry: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    """Call the existing dataset preparation function."""
    datasets_dir = project_root / "datasets"
    remove_for_force(datasets_dir / dataset_id / str(args.mode) / "processed", project_root, args.force)
    if dataset_id == "toyrag_demo":
        prepare_toyrag_demo(datasets_dir, mode=str(args.mode))
        return

    if dataset_id not in IMPLEMENTED_PREPARERS:
        raise DatasetPreparationError(f"No preparer is implemented for {dataset_id}.")
    default_size, prepare_func = IMPLEMENTED_PREPARERS[dataset_id]
    sample_size = resolve_sample_size(entry, args, default_size)
    prepare_func(datasets_dir, sample_size=sample_size, mode=str(args.mode))


def resolve_sample_size(
    entry: dict[str, Any],
    args: argparse.Namespace,
    default_size: int | None,
) -> int | None:
    """Resolve sample size for mode and overrides."""
    if args.sample_size is not None:
        return args.sample_size
    if args.mode == "full":
        return None
    mode_sample_sizes = entry.get("mode_sample_sizes") or {}
    if isinstance(mode_sample_sizes, dict) and args.mode in mode_sample_sizes:
        return int(mode_sample_sizes[args.mode])
    if args.mode == "demo":
        return 20
    if args.mode == "mini":
        return int(entry.get("default_sample_size") or default_size or 100)
    if args.mode == "small":
        return max(int(entry.get("default_sample_size") or default_size or 100), 500)
    return int(entry.get("default_sample_size") or default_size or 100)


def processed_paths(project_root: Path, dataset_id: str, mode: str) -> dict[str, Path]:
    """Return expected processed file paths."""
    return processed_paths_for_mode(project_root / "datasets", dataset_id, mode)


def validate_processed_files(paths: dict[str, Path]) -> None:
    """Validate required processed files exist."""
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise DatasetPreparationError("Missing processed files: " + ", ".join(missing))


def fill_existing_counts(paths: dict[str, Path], report: dict[str, Any]) -> None:
    """Fill row counts from processed files."""
    if paths["corpus"].exists():
        report["corpus_rows"] = count_jsonl(paths["corpus"])
    if paths["queries"].exists():
        report["query_rows"] = count_jsonl(paths["queries"])
    if paths["qrels"].exists():
        report["qrels_rows"] = count_qrels(paths["qrels"])
    if report.get("sample_size") is None and report["query_rows"]:
        report["sample_size"] = report["query_rows"]


def count_jsonl(path: Path) -> int:
    """Count JSONL records."""
    with path.open("r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def count_qrels(path: Path) -> int:
    """Count qrels rows excluding the header."""
    with path.open("r", encoding="utf-8") as file:
        rows = sum(1 for line in file if line.strip())
    return max(0, rows - 1)


def remove_for_force(path: Path, project_root: Path, force: bool) -> None:
    """Remove an output path only when --force is selected."""
    if not force or not path.exists():
        return
    resolved_root = project_root.resolve()
    resolved_path = path.resolve()
    if resolved_root not in (resolved_path, *resolved_path.parents):
        raise RuntimeError(f"Refusing to remove outside project root: {path}")
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def confirm_full_faiss_if_needed(args: argparse.Namespace, dataset_id: str) -> None:
    """Warn before building FAISS for full datasets."""
    if args.mode != "full" or args.yes or not args.confirm_full:
        return
    response = input(
        f"Build FAISS for full dataset '{dataset_id}'? This may be slow and large. [y/N] "
    ).strip().lower()
    if response not in {"y", "yes"}:
        raise RetrieverError("FAISS build cancelled by user.")


def finish_report(
    project_root: Path,
    dataset_id: str,
    report: dict[str, Any],
    started_perf: float,
    dry_run: bool,
) -> dict[str, Any]:
    """Finalize and optionally write one dataset report."""
    report["build_end_time"] = utc_now()
    report["duration_seconds"] = perf_counter() - started_perf
    write_report_if_needed(project_root, dataset_id, report, dry_run)
    return report


def write_report_if_needed(
    project_root: Path,
    dataset_id: str,
    report: dict[str, Any],
    dry_run: bool,
) -> None:
    """Write per-dataset report unless dry-run is active."""
    if dry_run:
        return
    report_path = project_root / "datasets" / dataset_id / "build_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, report)
    mode = str(report.get("mode") or "").strip()
    if mode:
        write_json(report_path.with_name(f"build_report_{mode}.json"), report)


def write_global_log(project_root: Path, payload: dict[str, Any]) -> Path:
    """Write global preparation log."""
    log_dir = project_root / "runs" / "dataset_preparation_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"prepare_{timestamp}.json"
    write_json(log_path, payload)
    return log_path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON with stable formatting."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")


def utc_now() -> str:
    """Return current UTC timestamp."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def format_report_line(report: dict[str, Any]) -> str:
    """Return one console summary line."""
    status = report["status"].upper()
    dataset_id = report["dataset_id"]
    if report.get("errors"):
        return f"[{status}] {dataset_id}: {'; '.join(report['errors'])}"
    return (
        f"[{status}] {dataset_id}: corpus={report['corpus_rows']} "
        f"queries={report['query_rows']} chunks={report['chunk_count']}"
    )


def print_summary_table(reports: list[dict[str, Any]]) -> None:
    """Print a compact preparation summary table."""
    if not reports:
        return
    rows = []
    for report in reports:
        rows.append(
            [
                str(report.get("dataset_id", "")),
                str(report.get("status", "")),
                str(report.get("corpus_rows", 0)),
                str(report.get("query_rows", 0)),
                str(report.get("chunk_count", 0)),
                yes_no(path_exists(report.get("bm25_index_path"))),
                yes_no(path_exists(report.get("faiss_index_path"))),
                yes_no(path_exists(report.get("graph_index_path"))),
                yes_no(path_exists(report.get("raptor_hierarchy_path"))),
                format_duration(float(report.get("duration_seconds") or 0.0)),
            ]
        )
    headers = [
        "dataset_id",
        "status",
        "corpus",
        "queries",
        "chunks",
        "bm25",
        "faiss",
        "graph",
        "raptor",
        "duration",
    ]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    print("\nSummary")
    print(" | ".join(headers[index].ljust(widths[index]) for index in range(len(headers))))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(row[index].ljust(widths[index]) for index in range(len(row))))


def yes_no(value: bool) -> str:
    """Return a short yes/no value for summary tables."""
    return "yes" if value else "no"


def path_exists(value: Any) -> bool:
    """Return whether a non-empty path exists."""
    if not value:
        return False
    return Path(str(value)).exists()


def format_duration(seconds: float) -> str:
    """Format elapsed seconds compactly."""
    if seconds < 1:
        return f"{seconds:.2f}s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes)}m {remainder:.0f}s"


if __name__ == "__main__":
    raise SystemExit(main())
