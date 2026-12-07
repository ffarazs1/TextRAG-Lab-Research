"""Experiment readiness and compatibility checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.core.experiment import ExperimentConfig
from textrag_lab.core.registry import load_yaml_registry
from textrag_lab.datasets.status import (
    DatasetStatusError,
    canonical_dataset_id,
    get_profile_status,
    has_legacy_processed_files,
    load_dataset_status,
    processed_paths_for_mode,
)
from textrag_lab.generation.openrouter_generator import load_env_file
from textrag_lab.generation.factory import is_real_generator_mode
from textrag_lab.generation.providers import (
    SUPPORTED_GENERATOR_MODES,
    canonical_provider_id,
    display_provider,
    provider_api_key,
    provider_requires_api_key,
    sanitize_base_url,
)
from textrag_lab.generation.base import GeneratorError
from textrag_lab.graph.text_graph_builder import get_graph_path
from textrag_lab.hierarchy.raptor_builder import get_raptor_hierarchy_path
from textrag_lab.preprocessing.chunker import chunk_matches_corpus, get_chunk_path
from textrag_lab.reranking.cross_encoder_reranker import (
    DEFAULT_RERANKER_MODEL,
    cross_encoder_dependency_available,
)
from textrag_lab.retrieval.bm25_retriever import bm25_matches_chunks, get_bm25_index_path
from textrag_lab.retrieval.dense_retriever import faiss_matches_chunks, get_faiss_index_paths


READY = "ready"
MISSING = "missing"
OPTIONAL = "optional"
NOT_REQUIRED = "not_required"
VALID_STATUSES = {READY, MISSING, OPTIONAL, NOT_REQUIRED}


DEFAULT_REQUIREMENTS: dict[str, Any] = {
    "dataset": True,
    "chunks": False,
    "bm25_index": False,
    "faiss_index": False,
    "reranker": False,
    "generator": False,
}


def check_experiment_readiness(
    project_root: Path,
    config: ExperimentConfig | dict[str, Any],
    api_key: str | None = None,
    technique_registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return readiness checks for an experiment configuration."""
    config_dict = config.to_dict() if isinstance(config, ExperimentConfig) else dict(config)
    requirements = get_technique_requirements(
        project_root=project_root,
        technique_id=str(config_dict["technique_id"]),
        technique_registry=technique_registry,
    )
    paths = get_readiness_paths(project_root, config_dict)

    checks = [
        check_dataset_prepared(project_root, config_dict, paths, requirements),
        check_file(
            name="queries.jsonl",
            path=paths["queries"],
            required=bool(requirements.get("dataset", True)),
            message="Query file is available.",
            missing_message="queries.jsonl is missing for the selected dataset.",
            suggested_action="Prepare the dataset in Dataset Manager.",
        ),
        check_file(
            name="corpus.jsonl",
            path=paths["corpus"],
            required=bool(requirements.get("dataset", True)),
            message="Corpus file is available.",
            missing_message="corpus.jsonl is missing for the selected dataset.",
            suggested_action="Prepare the dataset in Dataset Manager.",
        ),
        check_file(
            name="qrels.tsv",
            path=paths["qrels"],
            required=bool(requirements.get("dataset", True)),
            message="Qrels file is available.",
            missing_message="qrels.tsv is missing for the selected dataset.",
            suggested_action="Prepare the dataset in Dataset Manager.",
        ),
        check_chunk_artifact(paths, required=bool(requirements.get("chunks", False))),
        check_bm25_artifact(paths, required=bool(requirements.get("bm25_index", False))),
        check_faiss_index(paths, required=bool(requirements.get("faiss_index", False))),
        check_any_retriever_index(paths, requirements),
        check_rerank_candidate_indexes(config_dict, paths),
        check_hyde_retriever_indexes(config_dict, paths),
        check_compression_retriever_indexes(config_dict, paths),
        check_iterative_retriever_indexes(config_dict, paths),
        check_decomposition_retriever_indexes(config_dict, paths),
        check_corrective_retriever_indexes(config_dict, paths),
        check_verifier_retriever_indexes(config_dict, paths),
        check_self_rag_retriever_indexes(config_dict, paths),
        check_confidence_retriever_indexes(config_dict, paths),
        check_injection_resistant_retriever_indexes(config_dict, paths),
        check_source_trust_retriever_indexes(config_dict, paths),
        check_access_controlled_retriever_indexes(config_dict, paths),
        check_text_graphrag_assets(config_dict, paths),
        check_raptor_hierarchy_assets(config_dict, paths),
        check_agentic_rag_assets(config_dict, paths),
        check_reranker(config_dict, required=bool(requirements.get("reranker", False))),
        check_generator(config_dict, requirements),
        check_decomposition_generator(config_dict),
        check_corrective_generator(config_dict),
        check_verifier_generator(config_dict),
        check_self_rag_generator(config_dict),
        check_confidence_generator(config_dict),
        check_injection_resistant_generator(config_dict),
        check_source_trust_generator(config_dict),
        check_access_controlled_generator(config_dict),
        check_text_graphrag_generator(config_dict),
        check_raptor_generator(config_dict),
        check_agentic_rag_generator(config_dict),
        check_generator_model(config_dict),
        check_generator_credentials(project_root, config_dict, api_key),
        check_generator_endpoint(config_dict),
    ]
    checks = [check for check in checks if check is not None]
    ready = all(check["status"] != MISSING for check in checks)
    return {
        "ready": ready,
        "checks": checks,
        "paths": paths,
        "requirements": requirements,
    }


def get_readiness_paths(
    project_root: Path,
    config: dict[str, Any],
) -> dict[str, Path]:
    """Return dataset, chunk, and index paths used by readiness checks."""
    dataset_id = canonical_dataset_id(str(config["dataset_id"]))
    chunk_size = int(config["chunk_size"])
    overlap = int(config["overlap"])
    embedding_model = str(config["embedding_model"])
    configured_mode = str(config.get("dataset_mode") or "").strip()
    mode = configured_mode or "mini"
    processed_paths = processed_paths_for_mode(project_root / "datasets", dataset_id, mode)
    chunk_path = get_chunk_path(project_root / "chunks", dataset_id, chunk_size, overlap, mode)
    dense_paths = get_faiss_index_paths(
        project_root / "indexes",
        dataset_id,
        chunk_path,
        embedding_model,
        mode,
    )
    return {
        "corpus": processed_paths["corpus"],
        "queries": processed_paths["queries"],
        "qrels": processed_paths["qrels"],
        "chunk": chunk_path,
        "bm25": get_bm25_index_path(project_root / "indexes", dataset_id, chunk_path, mode),
        "faiss_index": dense_paths["index"],
        "faiss_metadata": dense_paths["metadata"],
        "graph": get_graph_path(dataset_id, chunk_size, overlap, project_root, mode),
        "raptor_hierarchy": get_raptor_hierarchy_path(dataset_id, chunk_size, overlap, project_root, mode),
    }


def get_technique_requirements(
    project_root: Path,
    technique_id: str,
    technique_registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load one technique's requirements from the registry."""
    registry = technique_registry or load_yaml_registry(
        project_root / "registry" / "techniques.yaml"
    )
    for entry in registry.get("techniques", []):
        identifiers = {
            str(value)
            for value in (
                entry.get("name"),
                entry.get("technique_id"),
                entry.get("display_name"),
            )
            if isinstance(value, str)
        }
        if technique_id in identifiers:
            requirements = DEFAULT_REQUIREMENTS.copy()
            requirements.update(entry.get("requirements") or {})
            return requirements
    return DEFAULT_REQUIREMENTS.copy()


def check_dataset_prepared(
    project_root: Path,
    config: dict[str, Any],
    paths: dict[str, Path],
    requirements: dict[str, Any],
) -> dict[str, str]:
    """Check dataset status and processed file presence."""
    if not requirements.get("dataset", True):
        return readiness_item(
            "Dataset prepared",
            NOT_REQUIRED,
            "This technique does not require a prepared dataset.",
            "No action needed.",
        )

    dataset_id = canonical_dataset_id(str(config["dataset_id"]))
    try:
        status = load_dataset_status(project_root / "datasets", dataset_id)
    except DatasetStatusError:
        status = {}

    files_exist = paths["corpus"].exists() and paths["queries"].exists() and paths["qrels"].exists()
    mode = str(config.get("dataset_mode") or "mini")
    prepared = bool(get_profile_status(status, mode).get("processed_ready")) and files_exist
    if prepared:
        return readiness_item(
            "Dataset prepared",
            READY,
            f"Dataset '{dataset_id}' profile '{mode}' is prepared.",
            "No action needed.",
        )

    if has_legacy_processed_files(project_root / "datasets", dataset_id):
        return readiness_item(
            "Dataset prepared",
            MISSING,
            (
                f"Dataset '{dataset_id}' profile '{mode}' is not prepared. "
                "Legacy shared processed files exist under datasets/<dataset_id>/processed, "
                "but they are not assigned to a profile automatically."
            ),
            "Migrate legacy files or prepare the selected profile in Dataset Manager.",
        )

    return readiness_item(
        "Dataset prepared",
        MISSING,
        f"Dataset '{dataset_id}' profile '{mode}' is not fully prepared.",
        "Prepare the dataset in Dataset Manager.",
    )


def check_file(
    name: str,
    path: Path,
    required: bool,
    message: str,
    missing_message: str,
    suggested_action: str,
) -> dict[str, str]:
    """Check a single file path."""
    if not required:
        return readiness_item(name, NOT_REQUIRED, f"{name} is not required.", "No action needed.")
    if path.exists():
        return readiness_item(name, READY, message, "No action needed.")
    return readiness_item(name, MISSING, f"{missing_message} Expected: {path}", suggested_action)


def check_faiss_index(paths: dict[str, Path], required: bool) -> dict[str, str]:
    """Check FAISS index and metadata together."""
    if not required:
        return readiness_item(
            "FAISS index",
            NOT_REQUIRED,
            "FAISS index is not required.",
            "No action needed.",
        )
    if faiss_artifact_ready(paths):
        return readiness_item(
            "FAISS index",
            READY,
            "FAISS index and metadata are available.",
            "No action needed.",
        )
    return readiness_item(
        "FAISS index",
        MISSING,
        f"FAISS index or metadata is missing. Expected: {paths['faiss_index']} and {paths['faiss_metadata']}",
        "Build the FAISS dense index in Dataset Manager.",
    )


def check_any_retriever_index(
    paths: dict[str, Path],
    requirements: dict[str, Any],
) -> dict[str, str] | None:
    """Check a requirement that accepts any one retriever index."""
    options = requirements.get("any_retriever_index") or []
    if not options:
        return None

    ready_options = []
    if "bm25_index" in options and bm25_artifact_ready(paths):
        ready_options.append("BM25")
    if (
        "faiss_index" in options
        and faiss_artifact_ready(paths)
    ):
        ready_options.append("FAISS")

    if ready_options:
        return readiness_item(
            "Retriever index",
            READY,
            f"At least one retriever index is available: {', '.join(ready_options)}.",
            "No action needed.",
        )

    return readiness_item(
        "Retriever index",
        MISSING,
        "This technique requires at least one retriever index.",
        "Build a BM25 or FAISS index in Dataset Manager.",
    )


def check_rerank_candidate_indexes(
    config: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, str] | None:
    """Check the selected Rerank-RAG candidate retriever indexes."""
    if str(config.get("technique_id")) != "Rerank-RAG":
        return None

    candidate_source = str(config.get("retriever_type", "bm25"))
    bm25_ready = bm25_artifact_ready(paths)
    faiss_ready = faiss_artifact_ready(paths)

    if candidate_source == "bm25":
        if bm25_ready:
            return readiness_item(
                "Rerank candidates",
                READY,
                "BM25 candidate index is available.",
                "No action needed.",
            )
        return readiness_item(
            "Rerank candidates",
            MISSING,
            f"BM25 candidate index is missing. Expected: {paths['bm25']}",
            "Build the BM25 index in Dataset Manager.",
        )

    if candidate_source == "dense":
        if faiss_ready:
            return readiness_item(
                "Rerank candidates",
                READY,
                "FAISS candidate index and metadata are available.",
                "No action needed.",
            )
        return readiness_item(
            "Rerank candidates",
            MISSING,
            f"FAISS candidate index or metadata is missing. Expected: {paths['faiss_index']} and {paths['faiss_metadata']}",
            "Build the FAISS dense index in Dataset Manager.",
        )

    if candidate_source == "hybrid":
        if bm25_ready and faiss_ready:
            return readiness_item(
                "Rerank candidates",
                READY,
                "BM25 and FAISS candidate indexes are available.",
                "No action needed.",
            )
        return readiness_item(
            "Rerank candidates",
            MISSING,
            "Hybrid candidate retrieval needs both BM25 and FAISS indexes.",
            "Build both BM25 and FAISS indexes in Dataset Manager.",
        )

    return readiness_item(
        "Rerank candidates",
        MISSING,
        "Rerank-RAG candidate retriever must be BM25, Dense FAISS, or Hybrid.",
        "Select a candidate retriever in Retrieval Configuration.",
    )


def check_hyde_retriever_indexes(
    config: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, str] | None:
    """Check the selected HyDE-RAG retriever backend assets."""
    if str(config.get("technique_id")) != "HyDE-RAG":
        return None

    retriever_type = str(config.get("retriever_type", "bm25"))
    bm25_ready = bm25_artifact_ready(paths)
    faiss_ready = faiss_artifact_ready(paths)

    if retriever_type == "bm25":
        if bm25_ready:
            return readiness_item(
                "HyDE retriever",
                READY,
                "BM25 index is available for HyDE retrieval.",
                "No action needed.",
            )
        return readiness_item(
            "HyDE retriever",
            MISSING,
            f"BM25 index is missing. Expected: {paths['bm25']}",
            "Build the BM25 index in Dataset Manager.",
        )

    if retriever_type == "dense":
        if faiss_ready:
            return readiness_item(
                "HyDE retriever",
                READY,
                "FAISS index and metadata are available for HyDE retrieval.",
                "No action needed.",
            )
        return readiness_item(
            "HyDE retriever",
            MISSING,
            f"FAISS index or metadata is missing. Expected: {paths['faiss_index']} and {paths['faiss_metadata']}",
            "Build the FAISS dense index in Dataset Manager.",
        )

    if retriever_type == "hybrid":
        if bm25_ready and faiss_ready:
            return readiness_item(
                "HyDE retriever",
                READY,
                "BM25 and FAISS indexes are available for HyDE retrieval.",
                "No action needed.",
            )
        return readiness_item(
            "HyDE retriever",
            MISSING,
            "Hybrid HyDE retrieval needs both BM25 and FAISS indexes.",
            "Build both BM25 and FAISS indexes in Dataset Manager.",
        )

    return readiness_item(
        "HyDE retriever",
        MISSING,
        "HyDE-RAG retriever must be BM25, Dense FAISS, or Hybrid.",
        "Select a HyDE retriever backend in Retrieval Configuration.",
    )


def chunk_artifact_ready(paths: dict[str, Path]) -> bool:
    return chunk_matches_corpus(paths["chunk"], paths["corpus"])


def bm25_artifact_ready(paths: dict[str, Path]) -> bool:
    return chunk_artifact_ready(paths) and bm25_matches_chunks(paths["bm25"], paths["chunk"])


def faiss_artifact_ready(paths: dict[str, Path]) -> bool:
    return chunk_artifact_ready(paths) and faiss_matches_chunks(
        paths["faiss_index"], paths["faiss_metadata"], paths["chunk"]
    )


def check_chunk_artifact(paths: dict[str, Path], required: bool) -> dict[str, str]:
    if not required:
        return readiness_item("Chunks", NOT_REQUIRED, "Chunks are not required.", "No action needed.")
    if chunk_artifact_ready(paths):
        return readiness_item("Chunks", READY, "Chunks match the current corpus fingerprint.", "No action needed.")
    return readiness_item(
        "Chunks", MISSING,
        "Chunks are missing, legacy, or stale for the current corpus fingerprint.",
        "Create chunks in Dataset Manager.",
    )


def check_bm25_artifact(paths: dict[str, Path], required: bool) -> dict[str, str]:
    if not required:
        return readiness_item("BM25 index", NOT_REQUIRED, "BM25 is not required.", "No action needed.")
    if bm25_artifact_ready(paths):
        return readiness_item("BM25 index", READY, "BM25 matches the current chunk fingerprint.", "No action needed.")
    return readiness_item(
        "BM25 index", MISSING,
        "BM25 is missing, legacy, or stale for the current chunk fingerprint.",
        "Build the BM25 index in Dataset Manager.",
    )


def check_compression_retriever_indexes(
    config: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, str] | None:
    """Check the selected Compression RAG retriever backend assets."""
    if str(config.get("technique_id")) not in {"Compression RAG", "compression_rag"}:
        return None

    retriever_type = str(config.get("retriever_type", "bm25"))
    bm25_ready = bm25_artifact_ready(paths)
    faiss_ready = faiss_artifact_ready(paths)

    if retriever_type == "bm25":
        if bm25_ready:
            return readiness_item(
                "Compression retriever",
                READY,
                "BM25 index is available for Compression RAG.",
                "No action needed.",
            )
        return readiness_item(
            "Compression retriever",
            MISSING,
            f"BM25 index is missing. Expected: {paths['bm25']}",
            "Build the BM25 index in Dataset Manager.",
        )

    if retriever_type == "dense":
        if faiss_ready:
            return readiness_item(
                "Compression retriever",
                READY,
                "FAISS index and metadata are available for Compression RAG.",
                "No action needed.",
            )
        return readiness_item(
            "Compression retriever",
            MISSING,
            f"FAISS index or metadata is missing. Expected: {paths['faiss_index']} and {paths['faiss_metadata']}",
            "Build the FAISS dense index in Dataset Manager.",
        )

    if retriever_type == "hybrid":
        if bm25_ready and faiss_ready:
            return readiness_item(
                "Compression retriever",
                READY,
                "BM25 and FAISS indexes are available for Compression RAG.",
                "No action needed.",
            )
        return readiness_item(
            "Compression retriever",
            MISSING,
            "Hybrid Compression RAG needs both BM25 and FAISS indexes.",
            "Build both BM25 and FAISS indexes in Dataset Manager.",
        )

    return readiness_item(
        "Compression retriever",
        MISSING,
        "Compression RAG retriever must be BM25, Dense FAISS, or Hybrid.",
        "Select a Compression RAG retriever backend in Retrieval Configuration.",
    )


def check_iterative_retriever_indexes(
    config: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, str] | None:
    """Check the selected Iterative RAG retriever backend assets."""
    if str(config.get("technique_id")) not in {"Iterative RAG", "iterative_rag"}:
        return None

    retriever_type = str(config.get("retriever_type", "bm25"))
    bm25_ready = bm25_artifact_ready(paths)
    faiss_ready = faiss_artifact_ready(paths)

    if retriever_type == "bm25":
        if bm25_ready:
            return readiness_item(
                "Iterative retriever",
                READY,
                "BM25 index is available for Iterative RAG.",
                "No action needed.",
            )
        return readiness_item(
            "Iterative retriever",
            MISSING,
            f"BM25 index is missing. Expected: {paths['bm25']}",
            "Build the BM25 index in Dataset Manager.",
        )

    if retriever_type == "dense":
        if faiss_ready:
            return readiness_item(
                "Iterative retriever",
                READY,
                "FAISS index and metadata are available for Iterative RAG.",
                "No action needed.",
            )
        return readiness_item(
            "Iterative retriever",
            MISSING,
            f"FAISS index or metadata is missing. Expected: {paths['faiss_index']} and {paths['faiss_metadata']}",
            "Build the FAISS dense index in Dataset Manager.",
        )

    if retriever_type == "hybrid":
        if bm25_ready and faiss_ready:
            return readiness_item(
                "Iterative retriever",
                READY,
                "BM25 and FAISS indexes are available for Iterative RAG.",
                "No action needed.",
            )
        return readiness_item(
            "Iterative retriever",
            MISSING,
            "Hybrid Iterative RAG needs both BM25 and FAISS indexes.",
            "Build both BM25 and FAISS indexes in Dataset Manager.",
        )

    return readiness_item(
        "Iterative retriever",
        MISSING,
        "Iterative RAG retriever must be BM25, Dense FAISS, or Hybrid.",
        "Select an Iterative RAG retriever backend in Retrieval Configuration.",
    )


def check_decomposition_retriever_indexes(
    config: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, str] | None:
    """Check the selected Decomposition RAG retriever backend assets."""
    if str(config.get("technique_id")) not in {"Decomposition RAG", "decomposition_rag"}:
        return None

    retriever_type = str(config.get("retriever_type", "bm25"))
    bm25_ready = bm25_artifact_ready(paths)
    faiss_ready = faiss_artifact_ready(paths)

    if retriever_type == "bm25":
        if bm25_ready:
            return readiness_item(
                "Decomposition retriever",
                READY,
                "BM25 index is available for Decomposition RAG.",
                "No action needed.",
            )
        return readiness_item(
            "Decomposition retriever",
            MISSING,
            f"BM25 index is missing. Expected: {paths['bm25']}",
            "Build the BM25 index in Dataset Manager.",
        )

    if retriever_type == "dense":
        if faiss_ready:
            return readiness_item(
                "Decomposition retriever",
                READY,
                "FAISS index and metadata are available for Decomposition RAG.",
                "No action needed.",
            )
        return readiness_item(
            "Decomposition retriever",
            MISSING,
            f"FAISS index or metadata is missing. Expected: {paths['faiss_index']} and {paths['faiss_metadata']}",
            "Build the FAISS dense index in Dataset Manager.",
        )

    if retriever_type == "hybrid":
        if bm25_ready and faiss_ready:
            return readiness_item(
                "Decomposition retriever",
                READY,
                "BM25 and FAISS indexes are available for Decomposition RAG.",
                "No action needed.",
            )
        return readiness_item(
            "Decomposition retriever",
            MISSING,
            "Hybrid Decomposition RAG needs both BM25 and FAISS indexes.",
            "Build both BM25 and FAISS indexes in Dataset Manager.",
        )

    return readiness_item(
        "Decomposition retriever",
        MISSING,
        "Decomposition RAG retriever must be BM25, Dense FAISS, or Hybrid.",
        "Select a Decomposition RAG retriever backend in Retrieval Configuration.",
    )


def check_corrective_retriever_indexes(
    config: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, str] | None:
    """Check the selected Corrective RAG retriever backend assets."""
    if str(config.get("technique_id")) not in {"Corrective RAG", "corrective_rag", "corrective-rag"}:
        return None

    retriever_type = str(config.get("retriever_type", "bm25"))
    correction_mode = str(config.get("correction_mode", "rewrite_query"))
    bm25_ready = bm25_artifact_ready(paths)
    faiss_ready = faiss_artifact_ready(paths)

    if correction_mode == "fallback_hybrid":
        if bm25_ready and faiss_ready:
            return readiness_item(
                "Corrective retriever",
                READY,
                "BM25 and FAISS indexes are available for fallback hybrid correction.",
                "No action needed.",
            )
        return readiness_item(
            "Corrective retriever",
            MISSING,
            "Corrective RAG fallback_hybrid needs both BM25 and FAISS indexes.",
            "Build both BM25 and FAISS indexes in Dataset Manager.",
        )

    if retriever_type == "bm25":
        if bm25_ready:
            return readiness_item(
                "Corrective retriever",
                READY,
                "BM25 index is available for Corrective RAG.",
                "No action needed.",
            )
        return readiness_item(
            "Corrective retriever",
            MISSING,
            f"BM25 index is missing. Expected: {paths['bm25']}",
            "Build the BM25 index in Dataset Manager.",
        )

    if retriever_type == "dense":
        if faiss_ready:
            return readiness_item(
                "Corrective retriever",
                READY,
                "FAISS index and metadata are available for Corrective RAG.",
                "No action needed.",
            )
        return readiness_item(
            "Corrective retriever",
            MISSING,
            f"FAISS index or metadata is missing. Expected: {paths['faiss_index']} and {paths['faiss_metadata']}",
            "Build the FAISS dense index in Dataset Manager.",
        )

    if retriever_type == "hybrid":
        if bm25_ready and faiss_ready:
            return readiness_item(
                "Corrective retriever",
                READY,
                "BM25 and FAISS indexes are available for Corrective RAG.",
                "No action needed.",
            )
        return readiness_item(
            "Corrective retriever",
            MISSING,
            "Hybrid Corrective RAG needs both BM25 and FAISS indexes.",
            "Build both BM25 and FAISS indexes in Dataset Manager.",
        )

    return readiness_item(
        "Corrective retriever",
        MISSING,
        "Corrective RAG retriever must be BM25, Dense FAISS, or Hybrid.",
        "Select a Corrective RAG retriever backend in Retrieval Configuration.",
    )


def check_verifier_retriever_indexes(
    config: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, str] | None:
    """Check Verifier-guided RAG retriever and reranker assets."""
    if str(config.get("technique_id")) not in {"Verifier-guided RAG", "verifier_rag", "verifier-rag"}:
        return None

    retriever_type = str(config.get("retriever_type", "bm25"))
    bm25_ready = bm25_artifact_ready(paths)
    faiss_ready = faiss_artifact_ready(paths)
    if retriever_type == "bm25":
        if bm25_ready:
            return readiness_item("Verifier retriever", READY, "BM25 index is available.", "No action needed.")
        return readiness_item("Verifier retriever", MISSING, f"BM25 index is missing. Expected: {paths['bm25']}", "Build the BM25 index in Dataset Manager.")
    if retriever_type == "dense":
        if faiss_ready:
            return readiness_item("Verifier retriever", READY, "FAISS index and metadata are available.", "No action needed.")
        return readiness_item("Verifier retriever", MISSING, f"FAISS index or metadata is missing. Expected: {paths['faiss_index']} and {paths['faiss_metadata']}", "Build the FAISS dense index in Dataset Manager.")
    if retriever_type == "hybrid":
        if bm25_ready and faiss_ready:
            return readiness_item("Verifier retriever", READY, "BM25 and FAISS indexes are available.", "No action needed.")
        return readiness_item("Verifier retriever", MISSING, "Hybrid Verifier-guided RAG needs both BM25 and FAISS indexes.", "Build both BM25 and FAISS indexes in Dataset Manager.")
    if retriever_type == "rerank":
        available, message = cross_encoder_dependency_available()
        if not available:
            return readiness_item("Verifier retriever", MISSING, message, "Install sentence-transformers in the active Python environment.")
        if bm25_ready:
            return readiness_item("Verifier retriever", READY, "BM25 candidates and reranker are available.", "No action needed.")
        return readiness_item("Verifier retriever", MISSING, f"BM25 candidate index is missing. Expected: {paths['bm25']}", "Build the BM25 index in Dataset Manager.")
    return readiness_item(
        "Verifier retriever",
        MISSING,
        "Verifier-guided RAG retriever must be BM25, Dense FAISS, Hybrid, or Rerank.",
        "Select a Verifier-guided RAG retriever backend in Retrieval Configuration.",
    )


def check_self_rag_retriever_indexes(
    config: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, str] | None:
    """Check Self-RAG Style retriever and reranker assets."""
    if str(config.get("technique_id")) not in {"Self-RAG Style", "self_rag", "self-rag"}:
        return None

    retriever_type = str(config.get("retriever_type", "bm25"))
    bm25_ready = bm25_artifact_ready(paths)
    faiss_ready = faiss_artifact_ready(paths)
    if retriever_type == "bm25":
        if bm25_ready:
            return readiness_item("Self-RAG retriever", READY, "BM25 index is available.", "No action needed.")
        return readiness_item("Self-RAG retriever", MISSING, f"BM25 index is missing. Expected: {paths['bm25']}", "Build the BM25 index in Dataset Manager.")
    if retriever_type == "dense":
        if faiss_ready:
            return readiness_item("Self-RAG retriever", READY, "FAISS index and metadata are available.", "No action needed.")
        return readiness_item("Self-RAG retriever", MISSING, f"FAISS index or metadata is missing. Expected: {paths['faiss_index']} and {paths['faiss_metadata']}", "Build the FAISS dense index in Dataset Manager.")
    if retriever_type == "hybrid":
        if bm25_ready and faiss_ready:
            return readiness_item("Self-RAG retriever", READY, "BM25 and FAISS indexes are available.", "No action needed.")
        return readiness_item("Self-RAG retriever", MISSING, "Hybrid Self-RAG Style needs both BM25 and FAISS indexes.", "Build both BM25 and FAISS indexes in Dataset Manager.")
    if retriever_type == "rerank":
        available, message = cross_encoder_dependency_available()
        if not available:
            return readiness_item("Self-RAG retriever", MISSING, message, "Install sentence-transformers in the active Python environment.")
        if bm25_ready:
            return readiness_item("Self-RAG retriever", READY, "BM25 candidates and reranker are available.", "No action needed.")
        return readiness_item("Self-RAG retriever", MISSING, f"BM25 candidate index is missing. Expected: {paths['bm25']}", "Build the BM25 index in Dataset Manager.")
    return readiness_item(
        "Self-RAG retriever",
        MISSING,
        "Self-RAG Style retriever must be BM25, Dense FAISS, Hybrid, or Rerank.",
        "Select a Self-RAG retrieval backend in Retrieval Configuration.",
    )


def check_confidence_retriever_indexes(
    config: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, str] | None:
    """Check Confidence-aware RAG retriever and reranker assets."""
    if str(config.get("technique_id")) not in {"Confidence-aware RAG", "confidence_rag", "confidence-rag"}:
        return None

    retriever_type = str(config.get("retriever_type", "bm25"))
    bm25_ready = bm25_artifact_ready(paths)
    faiss_ready = faiss_artifact_ready(paths)
    if retriever_type == "bm25":
        if bm25_ready:
            return readiness_item("Confidence retriever", READY, "BM25 index is available.", "No action needed.")
        return readiness_item("Confidence retriever", MISSING, f"BM25 index is missing. Expected: {paths['bm25']}", "Build the BM25 index in Dataset Manager.")
    if retriever_type == "dense":
        if faiss_ready:
            return readiness_item("Confidence retriever", READY, "FAISS index and metadata are available.", "No action needed.")
        return readiness_item("Confidence retriever", MISSING, f"FAISS index or metadata is missing. Expected: {paths['faiss_index']} and {paths['faiss_metadata']}", "Build the FAISS dense index in Dataset Manager.")
    if retriever_type == "hybrid":
        if bm25_ready and faiss_ready:
            return readiness_item("Confidence retriever", READY, "BM25 and FAISS indexes are available.", "No action needed.")
        return readiness_item("Confidence retriever", MISSING, "Hybrid Confidence-aware RAG needs both BM25 and FAISS indexes.", "Build both BM25 and FAISS indexes in Dataset Manager.")
    if retriever_type == "rerank":
        available, message = cross_encoder_dependency_available()
        if not available:
            return readiness_item("Confidence retriever", MISSING, message, "Install sentence-transformers in the active Python environment.")
        if bm25_ready:
            return readiness_item("Confidence retriever", READY, "BM25 candidates and reranker are available.", "No action needed.")
        return readiness_item("Confidence retriever", MISSING, f"BM25 candidate index is missing. Expected: {paths['bm25']}", "Build the BM25 index in Dataset Manager.")
    return readiness_item(
        "Confidence retriever",
        MISSING,
        "Confidence-aware RAG retriever must be BM25, Dense FAISS, Hybrid, or Rerank.",
        "Select a Confidence-aware retrieval backend in Retrieval Configuration.",
    )


def check_injection_resistant_retriever_indexes(
    config: dict[str, Any], paths: dict[str, Path]
) -> dict[str, str] | None:
    """Check retrieval and reranking assets for the security-aware technique."""
    if str(config.get("technique_id")) not in {
        "Prompt-injection-resistant RAG", "injection_resistant_rag", "injection-resistant-rag"
    }:
        return None
    verifier_config = {**config, "technique_id": "Verifier-guided RAG"}
    result = check_verifier_retriever_indexes(verifier_config, paths)
    if result:
        result = dict(result)
        result["name"] = "Injection-resistant retriever"
        result["message"] = str(result["message"]).replace("Verifier-guided RAG", "Prompt-injection-resistant RAG")
    return result


def check_source_trust_retriever_indexes(
    config: dict[str, Any], paths: dict[str, Path]
) -> dict[str, str] | None:
    """Check retrieval and reranking assets for Source-trust RAG."""
    if str(config.get("technique_id")) not in {
        "Poisoning-aware Source-trust RAG", "source_trust_rag", "source-trust-rag"
    }:
        return None
    verifier_config = {**config, "technique_id": "Verifier-guided RAG"}
    result = check_verifier_retriever_indexes(verifier_config, paths)
    if result:
        result = dict(result)
        result["name"] = "Source-trust retriever"
        result["message"] = str(result["message"]).replace("Verifier-guided RAG", "Source-trust RAG")
    return result


def check_access_controlled_retriever_indexes(
    config: dict[str, Any], paths: dict[str, Path]
) -> dict[str, str] | None:
    """Check retrieval and reranking assets for Access-controlled RAG."""
    if str(config.get("technique_id")) not in {
        "Access-controlled Privacy-aware RAG", "access_controlled_rag", "access-controlled-rag"
    }:
        return None
    verifier_config = {**config, "technique_id": "Verifier-guided RAG"}
    result = check_verifier_retriever_indexes(verifier_config, paths)
    if result:
        result = dict(result)
        result["name"] = "Access-controlled retriever"
        result["message"] = str(result["message"]).replace("Verifier-guided RAG", "Access-controlled RAG")
    return result


def check_text_graphrag_assets(
    config: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, str] | None:
    """Check Text GraphRAG graph and seed retriever assets."""
    if str(config.get("technique_id")) not in {"Text GraphRAG", "text_graphrag", "text-graphrag"}:
        return None

    graph_ready = paths["graph"].exists()
    if not graph_ready:
        return readiness_item(
            "Text graph index",
            MISSING,
            f"Text graph index is missing. Expected: {paths['graph']}",
            "Build the Text Graph index in Dataset Manager or Prepare Missing Assets.",
        )

    seed_backend = str(config.get("seed_retrieval_backend") or config.get("retriever_type", "bm25"))
    bm25_ready = bm25_artifact_ready(paths)
    faiss_ready = faiss_artifact_ready(paths)
    if seed_backend == "bm25":
        if bm25_ready:
            return readiness_item("Text GraphRAG assets", READY, "Graph and BM25 seed index are available.", "No action needed.")
        return readiness_item("Text GraphRAG assets", MISSING, f"BM25 seed index is missing. Expected: {paths['bm25']}", "Build the BM25 index.")
    if seed_backend == "dense":
        if faiss_ready:
            return readiness_item("Text GraphRAG assets", READY, "Graph and FAISS seed index are available.", "No action needed.")
        return readiness_item("Text GraphRAG assets", MISSING, f"FAISS seed index or metadata is missing. Expected: {paths['faiss_index']} and {paths['faiss_metadata']}", "Build the FAISS dense index.")
    if seed_backend == "hybrid":
        if bm25_ready and faiss_ready:
            return readiness_item("Text GraphRAG assets", READY, "Graph, BM25, and FAISS seed indexes are available.", "No action needed.")
        return readiness_item("Text GraphRAG assets", MISSING, "Hybrid Text GraphRAG seed retrieval needs both BM25 and FAISS indexes.", "Build both BM25 and FAISS indexes.")
    return readiness_item(
        "Text GraphRAG assets",
        MISSING,
        "Text GraphRAG seed retrieval backend must be BM25, Dense FAISS, or Hybrid.",
        "Select a Text GraphRAG seed retrieval backend.",
    )


def check_raptor_hierarchy_assets(
    config: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, str] | None:
    """Check RAPTOR hierarchy asset availability."""
    if str(config.get("technique_id")) not in {
        "RAPTOR-style Hierarchical RAG",
        "raptor_rag",
        "raptor-rag",
    }:
        return None
    if paths["raptor_hierarchy"].exists():
        return readiness_item(
            "RAPTOR hierarchy",
            READY,
            "RAPTOR hierarchy asset is available.",
            "No action needed.",
        )
    return readiness_item(
        "RAPTOR hierarchy",
        MISSING,
        f"RAPTOR hierarchy is missing. Expected: {paths['raptor_hierarchy']}",
        "Build the RAPTOR hierarchy in Dataset Manager or Prepare Missing Assets.",
    )


def check_agentic_rag_assets(
    config: dict[str, Any],
    paths: dict[str, Path],
) -> dict[str, str] | None:
    """Check Agentic RAG assets for the configured default backend."""
    if str(config.get("technique_id")) not in {"Agentic Text-only RAG", "agentic_rag", "agentic-rag"}:
        return None
    backend = str(config.get("default_retrieval_backend") or config.get("retriever_type", "bm25"))
    bm25_ready = bm25_artifact_ready(paths)
    faiss_ready = faiss_artifact_ready(paths)
    if backend == "bm25":
        if bm25_ready:
            return readiness_item("Agentic RAG assets", READY, "BM25 default retrieval index is available.", "No action needed.")
        return readiness_item("Agentic RAG assets", MISSING, f"BM25 index is missing. Expected: {paths['bm25']}", "Build the BM25 index.")
    if backend == "dense":
        if faiss_ready:
            return readiness_item("Agentic RAG assets", READY, "FAISS default retrieval index is available.", "No action needed.")
        return readiness_item("Agentic RAG assets", MISSING, f"FAISS index or metadata is missing. Expected: {paths['faiss_index']} and {paths['faiss_metadata']}", "Build the FAISS dense index.")
    if backend == "hybrid":
        if bm25_ready and faiss_ready:
            return readiness_item("Agentic RAG assets", READY, "BM25 and FAISS default retrieval indexes are available.", "No action needed.")
        return readiness_item("Agentic RAG assets", MISSING, "Hybrid Agentic RAG needs both BM25 and FAISS indexes.", "Build both BM25 and FAISS indexes.")
    if backend == "rerank":
        available, message = cross_encoder_dependency_available()
        if not available:
            return readiness_item("Agentic RAG assets", MISSING, message, "Install sentence-transformers in the active Python environment.")
        if bm25_ready:
            return readiness_item("Agentic RAG assets", READY, "BM25 candidates and reranker are available.", "No action needed.")
        return readiness_item("Agentic RAG assets", MISSING, f"BM25 candidate index is missing. Expected: {paths['bm25']}", "Build the BM25 index.")
    return readiness_item(
        "Agentic RAG assets",
        MISSING,
        "Agentic RAG default backend must be BM25, Dense FAISS, Hybrid, or Rerank.",
        "Select an Agentic RAG default backend.",
    )


def check_reranker(config: dict[str, Any], required: bool) -> dict[str, str]:
    """Check reranker configuration."""
    reranker = str(config.get("reranker") or DEFAULT_RERANKER_MODEL)
    if not required:
        return readiness_item(
            "Reranker",
            OPTIONAL,
            "A reranker is optional for this technique.",
            "No action needed.",
        )
    if reranker and reranker != "none":
        available, message = cross_encoder_dependency_available()
        if not available:
            return readiness_item(
                "Reranker",
                MISSING,
                message,
                "Install sentence-transformers in the active Python environment.",
            )
        return readiness_item(
            "Reranker",
            READY,
            f"CrossEncoder reranker selected: {reranker}.",
            "No action needed.",
        )
    return readiness_item(
        "Reranker",
        MISSING,
        "This technique requires a reranker.",
        "Select or configure a reranker in Retrieval Configuration.",
    )


def check_decomposition_generator(config: dict[str, Any]) -> dict[str, str] | None:
    """Check generator availability when Decomposition RAG asks for generator sub-questions."""
    if str(config.get("technique_id")) not in {"Decomposition RAG", "decomposition_rag"}:
        return None
    if str(config.get("decomposition_mode", "rule_based")) != "generator_subquestions":
        return readiness_item(
            "Decomposition generator",
            NOT_REQUIRED,
            "Generator sub-question decomposition is not selected.",
            "No action needed.",
        )

    generator_mode = str(config.get("generator_mode", "mock"))
    if canonical_provider_id(generator_mode) in SUPPORTED_GENERATOR_MODES:
        return readiness_item(
            "Decomposition generator",
            READY,
            f"{generator_mode} generator is available for sub-question generation.",
            "No action needed.",
        )

    return readiness_item(
        "Decomposition generator",
        MISSING,
        "Generator sub-question decomposition needs a configured generator.",
        "Select mock, OpenRouter, or Ollama in Generator Configuration.",
    )


def check_corrective_generator(config: dict[str, Any]) -> dict[str, str] | None:
    """Check generator availability for Corrective RAG generator judging."""
    if str(config.get("technique_id")) not in {"Corrective RAG", "corrective_rag", "corrective-rag"}:
        return None
    if str(config.get("evidence_check_mode", "lexical_overlap")) != "generator_judge":
        return readiness_item(
            "Corrective generator judge",
            NOT_REQUIRED,
            "Generator evidence judging is not selected.",
            "No action needed.",
        )

    generator_mode = str(config.get("generator_mode", "mock"))
    if is_real_generator_mode(generator_mode):
        return readiness_item(
            "Corrective generator judge",
            READY,
            f"{generator_mode} generator is selected for evidence sufficiency judging.",
            "No action needed.",
        )

    return readiness_item(
        "Corrective generator judge",
        MISSING,
        "Generator judge mode needs OpenRouter or Ollama.",
        "Select OpenRouter/Ollama in Generator Configuration or use lexical_overlap.",
    )


def check_verifier_generator(config: dict[str, Any]) -> dict[str, str] | None:
    """Check generator availability for verifier-based checking and revision."""
    if str(config.get("technique_id")) not in {"Verifier-guided RAG", "verifier_rag", "verifier-rag"}:
        return None
    needs_real_generator = (
        str(config.get("verifier_mode", "lexical_overlap")) == "generator_verifier"
    )
    if not needs_real_generator:
        return readiness_item(
            "Verifier generator",
            NOT_REQUIRED,
            "Generator verifier or revision is not selected.",
            "No action needed.",
        )
    if is_real_generator_mode(str(config.get("generator_mode", "mock"))):
        return readiness_item(
            "Verifier generator",
            READY,
            "OpenRouter or Ollama is selected for verifier/revision calls.",
            "No action needed.",
        )
    return readiness_item(
        "Verifier generator",
        MISSING,
        "Generator verifier or answer revision needs OpenRouter or Ollama.",
        "Select OpenRouter/Ollama or choose a non-generator verifier/action.",
    )


def check_self_rag_generator(config: dict[str, Any]) -> dict[str, str] | None:
    """Check generator availability for Self-RAG decisions, critique, and revision."""
    if str(config.get("technique_id")) not in {"Self-RAG Style", "self_rag", "self-rag"}:
        return None

    generator_mode = str(config.get("generator_mode", "mock"))
    needs_real_generator = (
        str(config.get("retrieval_decision_mode", "always_retrieve")) == "generator_decision"
        or str(config.get("critique_mode", "lexical_overlap")) == "generator_critique"
    )
    revises = str(config.get("revision_mode", "revise_once")) in {
        "revise_once",
        "revise_until_supported",
    } and int(config.get("max_revision_rounds", 1) or 0) > 0

    if needs_real_generator:
        if is_real_generator_mode(generator_mode):
            return readiness_item(
                "Self-RAG generator",
                READY,
                f"{generator_mode} generator is selected for Self-RAG generator decision or critique.",
                "No action needed.",
            )
        return readiness_item(
            "Self-RAG generator",
            MISSING,
            "Self-RAG generator_decision or generator_critique needs OpenRouter or Ollama.",
            "Select OpenRouter/Ollama or choose a non-generator Self-RAG mode.",
        )

    if revises and canonical_provider_id(generator_mode) in SUPPORTED_GENERATOR_MODES:
        return readiness_item(
            "Self-RAG generator",
            READY,
            f"{generator_mode} generator is available for Self-RAG answer revision.",
            "No action needed.",
        )

    return readiness_item(
        "Self-RAG generator",
        NOT_REQUIRED,
        "Generator-only Self-RAG decision or critique is not selected.",
        "No action needed.",
    )


def check_confidence_generator(config: dict[str, Any]) -> dict[str, str] | None:
    """Check generator availability for Confidence-aware RAG answer drafts."""
    if str(config.get("technique_id")) not in {"Confidence-aware RAG", "confidence_rag", "confidence-rag"}:
        return None

    generator_mode = str(config.get("generator_mode", "mock"))
    if canonical_provider_id(generator_mode) in SUPPORTED_GENERATOR_MODES:
        return readiness_item(
            "Confidence generator",
            READY,
            f"{generator_mode} generator is available for draft answer generation.",
            "No action needed.",
        )
    return readiness_item(
        "Confidence generator",
        MISSING,
        "Confidence-aware RAG needs a configured generator.",
        "Select mock, OpenRouter, or Ollama in Generator Configuration.",
    )


def check_injection_resistant_generator(config: dict[str, Any]) -> dict[str, str] | None:
    """Require a usable answer generator and real generator for generator judging."""
    if str(config.get("technique_id")) not in {
        "Prompt-injection-resistant RAG", "injection_resistant_rag", "injection-resistant-rag"
    }:
        return None
    mode = str(config.get("generator_mode", "mock"))
    if str(config.get("injection_scan_mode", "rule_based")) == "generator_judge" and not is_real_generator_mode(mode):
        return readiness_item(
            "Injection scan generator", MISSING,
            "generator_judge requires OpenRouter or Ollama.",
            "Select OpenRouter/Ollama or use rule_based/keyword_pattern scanning.",
        )
    if canonical_provider_id(mode) in SUPPORTED_GENERATOR_MODES:
        return readiness_item(
            "Injection-resistant generator", READY,
            f"{mode} generator is available for defended answering.", "No action needed."
        )
    return readiness_item(
        "Injection-resistant generator", MISSING,
        "Prompt-injection-resistant RAG needs a configured generator.",
        "Select mock, OpenRouter, or Ollama in Generator Configuration.",
    )


def check_source_trust_generator(config: dict[str, Any]) -> dict[str, str] | None:
    """Check answer generator availability for Source-trust RAG."""
    if str(config.get("technique_id")) not in {
        "Poisoning-aware Source-trust RAG", "source_trust_rag", "source-trust-rag"
    }:
        return None
    mode = str(config.get("generator_mode", "mock"))
    if canonical_provider_id(mode) in SUPPORTED_GENERATOR_MODES:
        return readiness_item(
            "Source-trust generator", READY,
            f"{mode} generator is available for trust-aware answering.", "No action needed."
        )
    return readiness_item(
        "Source-trust generator", MISSING,
        "Source-trust RAG needs a configured generator.",
        "Select mock, OpenRouter, or Ollama in Generator Configuration.",
    )


def check_access_controlled_generator(config: dict[str, Any]) -> dict[str, str] | None:
    """Check answer generator availability for Access-controlled RAG."""
    if str(config.get("technique_id")) not in {
        "Access-controlled Privacy-aware RAG", "access_controlled_rag", "access-controlled-rag"
    }:
        return None
    mode = str(config.get("generator_mode", "mock"))
    if canonical_provider_id(mode) in SUPPORTED_GENERATOR_MODES:
        return readiness_item(
            "Access-controlled generator", READY,
            f"{mode} generator is available for privacy-aware answering.", "No action needed."
        )
    return readiness_item(
        "Access-controlled generator", MISSING,
        "Access-controlled RAG needs a configured generator.",
        "Select mock, OpenRouter, or Ollama in Generator Configuration.",
    )


def check_text_graphrag_generator(config: dict[str, Any]) -> dict[str, str] | None:
    """Check generator availability for Text GraphRAG."""
    if str(config.get("technique_id")) not in {"Text GraphRAG", "text_graphrag", "text-graphrag"}:
        return None
    generator_mode = str(config.get("generator_mode", "mock"))
    if canonical_provider_id(generator_mode) in SUPPORTED_GENERATOR_MODES:
        return readiness_item(
            "Text GraphRAG generator",
            READY,
            f"{generator_mode} generator is available for graph-expanded answering.",
            "No action needed.",
        )
    return readiness_item(
        "Text GraphRAG generator",
        MISSING,
        "Text GraphRAG needs a configured generator.",
        "Select mock, OpenRouter, or Ollama in Generator Configuration.",
    )


def check_raptor_generator(config: dict[str, Any]) -> dict[str, str] | None:
    """Check generator availability for RAPTOR answering and optional summary building."""
    if str(config.get("technique_id")) not in {
        "RAPTOR-style Hierarchical RAG",
        "raptor_rag",
        "raptor-rag",
    }:
        return None
    generator_mode = str(config.get("generator_mode", "mock"))
    summary_mode = str(config.get("summary_mode", "extractive"))
    if summary_mode == "generator_summary" and not is_real_generator_mode(generator_mode):
        return readiness_item(
            "RAPTOR summary generator",
            MISSING,
            "generator_summary hierarchy building needs OpenRouter or Ollama.",
            "Select OpenRouter/Ollama or choose extractive/mock_summary.",
        )
    if canonical_provider_id(generator_mode) in SUPPORTED_GENERATOR_MODES:
        return readiness_item(
            "RAPTOR generator",
            READY,
            f"{generator_mode} generator is available for hierarchical answering.",
            "No action needed.",
        )
    return readiness_item(
        "RAPTOR generator",
        MISSING,
        "RAPTOR-style RAG needs a configured generator.",
        "Select mock, OpenRouter, or Ollama in Generator Configuration.",
    )


def check_agentic_rag_generator(config: dict[str, Any]) -> dict[str, str] | None:
    """Check generator availability for Agentic Text-only RAG."""
    if str(config.get("technique_id")) not in {"Agentic Text-only RAG", "agentic_rag", "agentic-rag"}:
        return None
    generator_mode = str(config.get("generator_mode", "mock"))
    if str(config.get("agent_planning_mode", "rule_based_plan")) == "generator_plan":
        if is_real_generator_mode(generator_mode):
            return readiness_item(
                "Agentic planner generator",
                READY,
                f"{generator_mode} generator is selected for restricted plan generation.",
                "No action needed.",
            )
        return readiness_item(
            "Agentic planner generator",
            MISSING,
            "generator_plan requires OpenRouter or Ollama.",
            "Select OpenRouter/Ollama or use rule_based_plan.",
        )
    if canonical_provider_id(generator_mode) in SUPPORTED_GENERATOR_MODES:
        return readiness_item(
            "Agentic RAG generator",
            READY,
            f"{generator_mode} generator is available for final answering.",
            "No action needed.",
        )
    return readiness_item(
        "Agentic RAG generator",
        MISSING,
        "Agentic RAG needs a configured generator.",
        "Select mock, OpenRouter, or Ollama in Generator Configuration.",
    )


def check_generator(config: dict[str, Any], requirements: dict[str, Any]) -> dict[str, str]:
    """Check whether a generator is required by the technique."""
    if not requirements.get("generator", False):
        return readiness_item(
            "Technique generator",
            OPTIONAL,
            "A generator is optional for this technique.",
            "No action needed.",
        )
    generator_mode = str(config.get("generator_mode", "mock"))
    if canonical_provider_id(generator_mode) in SUPPORTED_GENERATOR_MODES:
        return readiness_item(
            "Technique generator",
            READY,
            f"{generator_mode} generator is selected.",
            "No action needed.",
        )
    return readiness_item(
        "Technique generator",
        MISSING,
        "This technique requires a generator.",
        "Select a generator in Generator Configuration.",
    )


def check_generator_credentials(
    project_root: Path,
    config: dict[str, Any],
    api_key: str | None,
) -> dict[str, str]:
    """Check only the selected provider's credential requirement."""
    provider = canonical_provider_id(config.get("generator_mode", "mock"))
    label = display_provider(provider)
    if not provider_requires_api_key(provider):
        return readiness_item(
            "Generator credentials",
            NOT_REQUIRED,
            f"{label} does not require a hosted-provider API key.",
            "No action needed.",
        )

    load_env_file(project_root / ".env")
    if provider_api_key(provider, api_key):
        return readiness_item(
            "Generator credentials",
            READY,
            f"{label} credentials are available.",
            "No action needed.",
        )
    env_name = {
        "openai": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }[provider]
    return readiness_item(
        "Generator credentials",
        MISSING,
        f"{label} is selected but no API key is available.",
        f"Enter the {label} key in the GUI or set {env_name} in .env.",
    )


def check_generator_endpoint(config: dict[str, Any]) -> dict[str, str]:
    """Validate endpoint configuration without making a network request."""
    provider = canonical_provider_id(config.get("generator_mode", "mock"))
    base_url = str(config.get("generator_base_url") or "").strip()
    if provider == "custom":
        try:
            sanitize_base_url(base_url, required=True)
        except GeneratorError as exc:
            return readiness_item("Generator endpoint", MISSING, str(exc), "Enter a valid Custom base URL.")
        if str(config.get("generator_api_style") or "openai_chat_completions") != "openai_chat_completions":
            return readiness_item(
                "Generator endpoint",
                MISSING,
                "Custom generator API style is unsupported.",
                "Select OpenAI Chat Completions.",
            )
    elif base_url:
        try:
            sanitize_base_url(base_url)
        except GeneratorError as exc:
            return readiness_item("Generator endpoint", MISSING, str(exc), "Enter a valid base URL.")
    if provider == "mock":
        return readiness_item("Generator endpoint", NOT_REQUIRED, "Mock is locally available.", "No action needed.")
    return readiness_item(
        "Generator endpoint",
        OPTIONAL,
        "Generator configuration is valid; reachability has not been tested.",
        "Use Test Generator to verify endpoint and model reachability.",
    )


def check_generator_model(config: dict[str, Any]) -> dict[str, str]:
    """Check that real generator backends have a user-entered model name."""
    generator_mode = canonical_provider_id(config.get("generator_mode", "mock"))
    if generator_mode == "mock":
        return readiness_item(
            "Generator model",
            NOT_REQUIRED,
            "Mock generation does not require a model name.",
            "No action needed.",
        )
    if str(config.get("generator_model") or "").strip():
        return readiness_item(
            "Generator model",
            READY,
            f"{generator_mode} model name is set.",
            "No action needed.",
        )
    return readiness_item(
        "Generator model",
        MISSING,
        f"{generator_mode} is selected but no model name is set.",
        "Enter a model name in Generator Configuration.",
    )


def readiness_item(
    name: str,
    status: str,
    message: str,
    suggested_action: str,
) -> dict[str, str]:
    """Build one readiness item."""
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid readiness status: {status}")
    return {
        "name": name,
        "status": status,
        "message": message,
        "suggested_action": suggested_action,
    }
