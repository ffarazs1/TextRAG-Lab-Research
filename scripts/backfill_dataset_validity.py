#!/usr/bin/env python3
"""Backfill dataset_validity metadata into existing status.json profiles."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from textrag_lab.datasets.arc_common import arc_validity_metadata  # noqa: E402
from textrag_lab.datasets.beir_adapter import beir_validity_metadata  # noqa: E402
from textrag_lab.datasets.beir_scifact import beir_scifact_validity_metadata  # noqa: E402
from textrag_lab.datasets.generic_hf_adapter import generic_validity_metadata  # noqa: E402
from textrag_lab.datasets.hotpotqa import hotpotqa_validity_metadata  # noqa: E402
from textrag_lab.datasets.legalbench_rag import legalbench_validity_metadata  # noqa: E402
from textrag_lab.datasets.medmcqa import medmcqa_validity_metadata  # noqa: E402
from textrag_lab.datasets.nq_open import nq_open_validity_metadata  # noqa: E402
from textrag_lab.datasets.openbookqa import openbookqa_validity_metadata  # noqa: E402
from textrag_lab.datasets.pubmedqa import pubmedqa_validity_metadata  # noqa: E402
from textrag_lab.datasets.scifact import scifact_validity_metadata  # noqa: E402
from textrag_lab.datasets.sciq import sciq_validity_metadata  # noqa: E402
from textrag_lab.datasets.squad import squad_validity_metadata  # noqa: E402
from textrag_lab.datasets.status import (  # noqa: E402
    get_status_path,
    load_dataset_status,
    processed_paths_for_mode,
    save_dataset_status,
)
from textrag_lab.datasets.toyrag_demo import toyrag_validity_metadata  # noqa: E402


MetadataProvider = Callable[[Path, str, str], dict[str, Any]]

GENERIC_DATASETS = {
    "triviaqa",
    "kilt",
    "twowiki",
    "musique",
    "bioasq",
    "medqa",
    "fever",
    "ragtruth",
    "cuad",
    "contractnli",
    "qasper",
    "narrativeqa",
    "govreport",
}
BEIR_DATASETS = {
    "beir_nfcorpus": ("BEIR-NFCorpus", "nfcorpus"),
    "beir_fiqa": ("BEIR-FiQA", "fiqa"),
    "beir_arguana": ("BEIR-ArguAna", "arguana"),
    "beir_trec_covid": ("BEIR-TREC-COVID", "trec-covid"),
}
STATIC_PROVIDERS: dict[str, Callable[[], dict[str, Any]]] = {
    "toyrag_demo": toyrag_validity_metadata,
    "squad": squad_validity_metadata,
    "hotpotqa": hotpotqa_validity_metadata,
    "nq_open": nq_open_validity_metadata,
    "openbookqa": openbookqa_validity_metadata,
    "medmcqa": medmcqa_validity_metadata,
    "pubmedqa": pubmedqa_validity_metadata,
    "scifact": scifact_validity_metadata,
    "sciq": sciq_validity_metadata,
    "beir_scifact": beir_scifact_validity_metadata,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--datasets", nargs="*", default=["all"])
    parser.add_argument(
        "--modes",
        nargs="*",
        default=["all"],
        help="Profile modes to backfill; default is all profiles present in status.json.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing non-empty dataset_validity blocks.")
    parser.add_argument("--dry-run", action="store_true", help="Report changes without writing status files.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    dataset_ids = select_dataset_ids(project_root, args.datasets)
    report = {
        "report_version": 1,
        "dry_run": bool(args.dry_run),
        "overwrite": bool(args.overwrite),
        "updated": [],
        "skipped": [],
    }

    for dataset_id in dataset_ids:
        provider = metadata_provider(dataset_id)
        if provider is None:
            report["skipped"].append({"dataset_id": dataset_id, "reason": "no_metadata_provider"})
            continue
        try:
            status = load_dataset_status(project_root / "datasets", dataset_id)
        except Exception as exc:  # noqa: BLE001 - migration should keep reporting.
            report["skipped"].append({"dataset_id": dataset_id, "reason": f"status_load_failed:{type(exc).__name__}:{exc}"})
            continue

        changed = False
        profiles = status.get("profiles") if isinstance(status.get("profiles"), dict) else {}
        selected_modes = sorted(profiles) if args.modes == ["all"] else list(args.modes)
        for mode in selected_modes:
            profile = profiles.get(mode)
            if not isinstance(profile, dict):
                report["skipped"].append({"dataset_id": dataset_id, "mode": mode, "reason": "missing_profile"})
                continue
            existing = profile.get("dataset_validity")
            if isinstance(existing, dict) and existing and not args.overwrite:
                report["skipped"].append({"dataset_id": dataset_id, "mode": mode, "reason": "already_has_metadata"})
                continue
            if not profile_looks_prepared(project_root, dataset_id, mode, profile):
                report["skipped"].append({"dataset_id": dataset_id, "mode": mode, "reason": "profile_not_prepared"})
                continue
            metadata = provider(project_root, dataset_id, mode)
            if not metadata:
                report["skipped"].append({"dataset_id": dataset_id, "mode": mode, "reason": "metadata_empty"})
                continue
            metadata = conservative_backfilled_metadata(metadata)
            profile["dataset_validity"] = metadata
            changed = True
            report["updated"].append(
                {
                    "dataset_id": dataset_id,
                    "mode": mode,
                    "corpus_type": metadata.get("corpus_type", ""),
                    "evaluation_split": metadata.get("evaluation_split", ""),
                    "leakage_status": metadata.get("leakage_status", ""),
                    "validation_status": metadata.get("validation_status", ""),
                    "publication_valid": bool(metadata.get("publication_valid", False)),
                }
            )
        if changed and not args.dry_run:
            save_dataset_status(get_status_path(project_root / "datasets", dataset_id), status)

    output_path = args.output or project_root / "runs" / "dataset_validity_backfill.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")
    print(f"Updated profiles: {len(report['updated'])}")
    print(f"Skipped entries: {len(report['skipped'])}")
    return 0


def select_dataset_ids(project_root: Path, requested: list[str]) -> list[str]:
    if requested != ["all"]:
        return sorted(set(requested))
    ids: set[str] = set()
    registry = project_root / "registry" / "datasets.yaml"
    if registry.exists():
        ids.update(parse_registry_dataset_ids(registry))
    datasets_dir = project_root / "datasets"
    if datasets_dir.exists():
        ids.update(path.name for path in datasets_dir.iterdir() if path.is_dir())
    return sorted(ids)


def parse_registry_dataset_ids(path: Path) -> list[str]:
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("dataset_id:"):
            ids.append(stripped.split(":", 1)[1].strip())
    return ids


def metadata_provider(dataset_id: str) -> MetadataProvider | None:
    if dataset_id in STATIC_PROVIDERS:
        return lambda _root, _dataset_id, _mode: STATIC_PROVIDERS[dataset_id]()
    if dataset_id == "arc_easy":
        return lambda _root, _dataset_id, _mode: arc_validity_metadata("ARC-Easy")
    if dataset_id == "arc_challenge":
        return lambda _root, _dataset_id, _mode: arc_validity_metadata("ARC-Challenge")
    if dataset_id == "legalbench_rag":
        return lambda _root, _dataset_id, _mode: legalbench_validity_metadata("multiple_sources")
    if dataset_id in BEIR_DATASETS:
        display_name, beir_name = BEIR_DATASETS[dataset_id]
        return lambda root, current_id, mode: beir_validity_metadata(
            display_name,
            beir_name,
            infer_evaluation_split(root, current_id, mode, default="test"),
        )
    if dataset_id in GENERIC_DATASETS:
        return generic_metadata
    return None


def conservative_backfilled_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Mark adapter-derived metadata as provisional until real files are audited."""
    backfilled = dict(metadata)
    backfilled["original_publication_valid"] = bool(metadata.get("publication_valid", False))
    backfilled["publication_valid"] = False
    backfilled["validation_status"] = "backfilled_unverified"
    backfilled["provisional_metadata"] = True
    backfilled["provisional_reason"] = (
        "Backfilled from adapter metadata and local row hints without auditing the "
        "stored corpus, queries, and qrels."
    )
    return backfilled


def generic_metadata(project_root: Path, dataset_id: str, mode: str) -> dict[str, Any]:
    display_name = display_name_for_dataset(project_root, dataset_id)
    source_dataset = infer_source_dataset(project_root, dataset_id, mode)
    split = infer_evaluation_split(project_root, dataset_id, mode, default="unknown")
    return generic_validity_metadata(
        display_name=display_name,
        source_dataset=source_dataset,
        evaluation_split=split,
        corpus_type="derived",
    )


def display_name_for_dataset(project_root: Path, dataset_id: str) -> str:
    registry = project_root / "registry" / "datasets.yaml"
    if registry.exists():
        current_id = ""
        for line in registry.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("dataset_id:"):
                current_id = stripped.split(":", 1)[1].strip()
            elif current_id == dataset_id and (stripped.startswith("display_name:") or stripped.startswith("name:")):
                return stripped.split(":", 1)[1].strip()
    return dataset_id


def profile_looks_prepared(project_root: Path, dataset_id: str, mode: str, profile: dict[str, Any]) -> bool:
    paths = processed_paths_for_mode(project_root / "datasets", dataset_id, mode)
    if any(path.exists() for path in paths.values()):
        return True
    if profile.get("processed_ready"):
        return True
    return any(profile.get(field) not in (None, 0, "") for field in ("corpus_rows", "query_rows", "qrels_rows"))


def infer_source_dataset(project_root: Path, dataset_id: str, mode: str) -> str:
    metadata_source = first_row_metadata_value(project_root, dataset_id, mode, "source_dataset")
    if metadata_source:
        return metadata_source
    candidates = source_candidates_from_adapter(project_root, dataset_id)
    if candidates:
        return candidates[0]
    return "unknown_existing_processed_files"


def infer_evaluation_split(project_root: Path, dataset_id: str, mode: str, *, default: str) -> str:
    split = first_row_metadata_value(project_root, dataset_id, mode, "source_split")
    if split and split != "corpus":
        return split
    return default


def first_row_metadata_value(project_root: Path, dataset_id: str, mode: str, key: str) -> str:
    for kind in ("queries", "corpus"):
        path = processed_paths_for_mode(project_root / "datasets", dataset_id, mode)[kind]
        value = first_jsonl_metadata_value(path, key)
        if value:
            return value
    legacy_path = project_root / "datasets" / dataset_id / "processed"
    for filename in ("queries.jsonl", "corpus.jsonl"):
        value = first_jsonl_metadata_value(legacy_path / filename, key)
        if value:
            return value
    return ""


def first_jsonl_metadata_value(path: Path, key: str) -> str:
    if not path.exists():
        return ""
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                return ""
            metadata = row.get("metadata") if isinstance(row, dict) else {}
            if isinstance(metadata, dict) and metadata.get(key):
                return str(metadata[key])
            return ""
    return ""


def source_candidates_from_adapter(project_root: Path, dataset_id: str) -> list[str]:
    path = project_root / "src" / "textrag_lab" / "datasets" / f"{dataset_id}.py"
    if not path.exists():
        return []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return []
    candidates: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "source_candidates":
            value = literal_eval(node.value)
            if isinstance(value, list):
                for item in value:
                    if not isinstance(item, tuple) or not item:
                        continue
                    source = str(item[0])
                    config = str(item[1]) if len(item) > 1 and item[1] is not None else ""
                    candidates.append(f"{source}/{config}" if config else source)
    return candidates


def literal_eval(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        return None


if __name__ == "__main__":
    raise SystemExit(main())
