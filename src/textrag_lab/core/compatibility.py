"""Registry-based compatibility helpers for TextRAG-Lab."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from textrag_lab.core.registry import load_registries


from textrag_lab.core.registry import default_registry_dir

REGISTRY_DIR = default_registry_dir()


@lru_cache(maxsize=1)
def default_registries() -> dict[str, dict[str, Any]]:
    """Load project registries for compatibility API calls without explicit state."""
    return load_registries(REGISTRY_DIR)


def get_registry_entry(
    registry: dict[str, Any],
    key: str,
    name: str,
) -> dict[str, Any]:
    """Return a registry entry by id/display name, or an empty mapping."""
    normalized_name = normalize_id(name)
    for entry in registry.get(key, []):
        if not isinstance(entry, dict):
            continue
        identifiers = {
            str(value)
            for value in (
                entry.get("name"),
                entry.get("dataset_id"),
                entry.get("technique_id"),
                entry.get("benchmark_id"),
                entry.get("metric_id"),
                entry.get("display_name"),
                entry.get("id"),
            )
            if isinstance(value, str)
        }
        if name in identifiers or normalized_name in {normalize_id(value) for value in identifiers}:
            return entry
    return {}


def registry_names(registry: dict[str, Any], key: str) -> list[str]:
    """Return stable entry names from a registry mapping."""
    names = []
    for entry in registry.get(key, []):
        if not isinstance(entry, dict):
            continue
        name = (
            entry.get("name")
            or entry.get("dataset_id")
            or entry.get("technique_id")
            or entry.get("benchmark_id")
            or entry.get("metric_id")
            or entry.get("display_name")
            or entry.get("id")
        )
        if isinstance(name, str):
            names.append(name)
    return names


def list_field(entry: dict[str, Any], field: str) -> list[str]:
    """Return a string list field from a registry entry."""
    value = entry.get(field, [])
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def get_recommended_techniques(
    dataset_id: str,
    registries: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Return technique ids/names recommended by the dataset registry entry."""
    registries = registries or default_registries()
    dataset = get_registry_entry(registries["datasets"], "datasets", dataset_id)
    return list_field(dataset, "recommended_techniques")


def get_recommended_benchmarks(
    dataset_id: str,
    registries: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Return benchmark ids/names recommended by the dataset registry entry."""
    registries = registries or default_registries()
    dataset = get_registry_entry(registries["datasets"], "datasets", dataset_id)
    return list_field(dataset, "recommended_benchmarks")


def get_required_assets(
    technique_id: str,
    registries: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Return required asset keys for a technique."""
    registries = registries or default_registries()
    technique = get_registry_entry(registries["techniques"], "techniques", technique_id)
    requires = list_field(technique, "requires")
    if requires:
        return requires

    requirements = technique.get("requirements")
    if not isinstance(requirements, dict):
        return []

    assets = []
    for asset, required in requirements.items():
        if isinstance(required, bool) and required:
            assets.append(str(asset))
        elif isinstance(required, list) and required:
            assets.append(str(asset))
    return assets


def is_benchmark_compatible(
    dataset_id: str,
    benchmark_id: str,
    registries: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Return whether a benchmark supports the selected dataset task type/files."""
    registries = registries or default_registries()
    dataset = get_registry_entry(registries["datasets"], "datasets", dataset_id)
    benchmark = get_registry_entry(registries["benchmarks"], "benchmarks", benchmark_id)
    if not dataset or not benchmark:
        return False

    task_types = list_field(benchmark, "compatible_task_types")
    task_type = str(dataset.get("task_type") or "")
    if task_types and task_type not in task_types:
        return False

    required_files = {normalize_file_requirement(value) for value in list_field(benchmark, "required_files")}
    dataset_file_support = {
        "corpus": bool(dataset.get("has_corpus", False)),
        "queries": bool(dataset.get("has_queries", False)),
        "qrels": bool(dataset.get("has_qrels", False)),
        "answers": bool(dataset.get("has_reference_answers", False)),
        "options": bool(dataset.get("has_options", False)),
        "supporting_facts": bool(dataset.get("has_supporting_facts", False)),
        "citations": bool(dataset.get("has_citations", False)),
    }
    for requirement in required_files:
        if requirement in dataset_file_support and not dataset_file_support[requirement]:
            return False

    required_fields = benchmark.get("required_fields", {})
    if isinstance(required_fields, dict):
        query_fields = required_fields.get("queries.jsonl", [])
        if isinstance(query_fields, list):
            if "reference_answer" in query_fields and not dataset_file_support["answers"]:
                return False
            if "choices" in query_fields and not dataset_file_support["options"]:
                return False
            if "correct_answer" in query_fields and not dataset_file_support["options"]:
                return False
            if "supporting_facts" in query_fields and not dataset_file_support["supporting_facts"]:
                return False
            if "citations" in query_fields and not dataset_file_support["citations"]:
                return False

    return True


def is_technique_compatible(
    dataset_id: str,
    technique_id: str,
    registries: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Return whether a technique supports the selected dataset task type."""
    registries = registries or default_registries()
    dataset = get_registry_entry(registries["datasets"], "datasets", dataset_id)
    technique = get_registry_entry(registries["techniques"], "techniques", technique_id)
    if not dataset or not technique:
        return False

    task_types = list_field(technique, "compatible_task_types")
    task_type = str(dataset.get("task_type") or "")
    if task_types and task_type not in task_types:
        return False

    return True


def explain_incompatibility(
    dataset_id: str,
    technique_id: str,
    benchmark_id: str,
    registries: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Return human-readable reasons a dataset/technique/benchmark combination is awkward."""
    registries = registries or default_registries()
    dataset = get_registry_entry(registries["datasets"], "datasets", dataset_id)
    technique = get_registry_entry(registries["techniques"], "techniques", technique_id)
    benchmark = get_registry_entry(registries["benchmarks"], "benchmarks", benchmark_id)
    reasons: list[str] = []

    if not dataset:
        reasons.append(f"Dataset '{dataset_id}' is not registered.")
        return reasons
    if not technique:
        reasons.append(f"Technique '{technique_id}' is not registered.")
    if not benchmark:
        reasons.append(f"Benchmark '{benchmark_id}' is not registered.")

    task_type = str(dataset.get("task_type") or "")
    dataset_label = display_label(dataset, dataset_id)
    if technique:
        technique_tasks = list_field(technique, "compatible_task_types")
        if technique_tasks and task_type not in technique_tasks:
            reasons.append(
                f"{display_label(technique, technique_id)} does not list task type '{task_type}' as compatible."
            )
        recommended = get_recommended_techniques(dataset_id, registries)
        if recommended and not value_matches(technique_id, recommended, technique):
            reasons.append(
                f"{display_label(technique, technique_id)} is not recommended for {dataset_label}."
            )

    if benchmark:
        benchmark_tasks = list_field(benchmark, "compatible_task_types")
        if benchmark_tasks and task_type not in benchmark_tasks:
            reasons.append(
                f"{display_label(benchmark, benchmark_id)} does not support task type '{task_type}'."
            )
        required_file_reasons = missing_dataset_requirements(dataset, benchmark)
        reasons.extend(required_file_reasons)
        recommended = get_recommended_benchmarks(dataset_id, registries)
        if recommended and not value_matches(benchmark_id, recommended, benchmark):
            reasons.append(
                f"{display_label(benchmark, benchmark_id)} is not a recommended benchmark for {dataset_label}."
            )

    return reasons


def component_compatibility_warnings(
    technique_id: str,
    retriever: str,
    embedding_model: str,
    reranker: str,
    generator: str,
    registries: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Return advisory warnings for technique/retriever/model component choices."""
    registries = registries or default_registries()
    technique = get_registry_entry(registries["techniques"], "techniques", technique_id)
    requirements = technique.get("requirements", {})
    required_assets = set(get_required_assets(technique_id, registries))
    warnings = []

    needs_sparse = "bm25_index" in required_assets
    needs_dense = "faiss_index" in required_assets
    needs_any_retriever = (
        "bm25_or_faiss_index" in required_assets
        or (isinstance(requirements, dict) and "any_retriever_index" in requirements)
    )

    if needs_sparse and retriever not in {"bm25", "hybrid"}:
        warnings.append(f"{display_label(technique, technique_id)} requires BM25 retrieval assets.")
    if needs_dense and retriever not in {"dense", "hybrid"}:
        warnings.append(f"{display_label(technique, technique_id)} requires dense FAISS retrieval assets.")
    if needs_any_retriever and retriever not in {"bm25", "dense", "hybrid"}:
        warnings.append(f"{display_label(technique, technique_id)} requires a BM25, dense, or hybrid retriever.")

    if retriever in {"dense", "hybrid"} or needs_dense:
        embedding = get_registry_entry(registries.get("embeddings", {}), "embeddings", embedding_model)
        if not embedding:
            warnings.append(f"Embedding model '{embedding_model}' is not registered.")
        elif str(embedding.get("status")) == "coming_soon":
            warnings.append(f"{display_label(embedding, embedding_model)} is cataloged but not available yet.")

    requires_reranker = "reranker" in required_assets
    if requires_reranker and reranker == "none":
        warnings.append(f"{display_label(technique, technique_id)} requires a reranker.")
    if reranker != "none":
        reranker_entry = get_registry_entry(registries.get("rerankers", {}), "rerankers", reranker)
        if not reranker_entry:
            warnings.append(f"Reranker '{reranker}' is not registered.")
        elif str(reranker_entry.get("status")) == "coming_soon":
            warnings.append(f"{display_label(reranker_entry, reranker)} is cataloged but not available yet.")

    if "generator" in required_assets or generator != "mock":
        generator_entry = get_registry_entry(registries.get("models", {}), "models", generator)
        if generator_entry and str(generator_entry.get("status")) == "coming_soon":
            warnings.append(f"{display_label(generator_entry, generator)} is cataloged but not available yet.")

    return unique(warnings)


def compatibility_warnings(
    dataset_name: str,
    technique_name: str,
    benchmark_names: list[str],
    registries: dict[str, dict[str, Any]],
    advanced_mode: bool = False,
) -> list[str]:
    """Return advisory warnings for non-recommended or incompatible selections."""
    warnings = []

    if not is_technique_compatible(dataset_name, technique_name, registries):
        warnings.extend(
            reason
            for reason in explain_incompatibility(
                dataset_name,
                technique_name,
                benchmark_names[0] if benchmark_names else "",
                registries,
            )
            if "benchmark" not in reason.lower()
        )
    elif not advanced_mode:
        recommended = get_recommended_techniques(dataset_name, registries)
        technique = get_registry_entry(registries["techniques"], "techniques", technique_name)
        if recommended and not value_matches(technique_name, recommended, technique):
            warnings.append(f"{technique_name} is not recommended for {dataset_name}.")

    for benchmark_name in benchmark_names:
        if not is_benchmark_compatible(dataset_name, benchmark_name, registries):
            warnings.extend(
                reason
                for reason in explain_incompatibility(
                    dataset_name,
                    technique_name,
                    benchmark_name,
                    registries,
                )
                if "benchmark" in reason.lower()
                or "requires" in reason.lower()
                or "does not support" in reason.lower()
            )
        elif not advanced_mode:
            recommended = get_recommended_benchmarks(dataset_name, registries)
            benchmark = get_registry_entry(registries["benchmarks"], "benchmarks", benchmark_name)
            if recommended and not value_matches(benchmark_name, recommended, benchmark):
                warnings.append(f"{benchmark_name} is not recommended for {dataset_name}.")

    return unique(warnings)


def recommended_techniques_for_dataset(
    dataset_name: str,
    registries: dict[str, dict[str, Any]],
    implemented_techniques: list[str] | tuple[str, ...],
) -> list[str]:
    """Return registry-recommended implemented techniques for a dataset."""
    recommended = get_recommended_techniques(dataset_name, registries)
    return [
        technique
        for technique in recommended
        if technique in implemented_techniques
        and get_registry_entry(registries["techniques"], "techniques", technique)
    ]


def recommended_benchmarks_for_dataset(
    dataset_name: str,
    registries: dict[str, dict[str, Any]],
) -> list[str]:
    """Return benchmarks explicitly recommended by the selected dataset."""
    recommended = get_recommended_benchmarks(dataset_name, registries)
    return [
        benchmark
        for benchmark in recommended
        if get_registry_entry(registries["benchmarks"], "benchmarks", benchmark)
    ]


def compatible_benchmarks_for_dataset(
    dataset_name: str,
    registries: dict[str, dict[str, Any]],
) -> list[str]:
    """Return benchmarks compatible with the dataset task type and available fields."""
    compatible = []
    for benchmark in registries["benchmarks"].get("benchmarks", []):
        if not isinstance(benchmark, dict):
            continue
        benchmark_id = str(
            benchmark.get("name")
            or benchmark.get("benchmark_id")
            or benchmark.get("display_name")
            or ""
        )
        if benchmark_id and is_benchmark_compatible(dataset_name, benchmark_id, registries):
            compatible.append(benchmark_id)
    return compatible


def recommended_benchmarks_for_combination(
    dataset_name: str,
    technique_name: str,
    registries: dict[str, dict[str, Any]],
) -> list[str]:
    """Return benchmark recommendations shared by dataset and technique."""
    dataset_recommended = recommended_benchmarks_for_dataset(dataset_name, registries)
    compatible = compatible_benchmarks_for_dataset(dataset_name, registries)
    technique = get_registry_entry(
        registries["techniques"],
        "techniques",
        technique_name,
    )
    technique_recommended = list_field(technique, "recommended_benchmarks")

    candidates = dataset_recommended or compatible
    if technique_recommended:
        shared = [
            benchmark
            for benchmark in candidates
            if any(normalize_id(benchmark) == normalize_id(item) for item in technique_recommended)
            and benchmark in compatible
        ]
        if shared:
            return shared

    return [benchmark for benchmark in candidates if benchmark in compatible]


def technique_options_for_dataset(
    dataset_name: str,
    registries: dict[str, dict[str, Any]],
    implemented_techniques: list[str] | tuple[str, ...],
    show_all: bool,
) -> list[str]:
    """Return technique options for the dataset and advanced-toggle state."""
    available = [
        technique
        for technique in registry_names(registries["techniques"], "techniques")
        if technique in implemented_techniques
    ]
    if show_all:
        return available

    recommended = recommended_techniques_for_dataset(
        dataset_name,
        registries,
        implemented_techniques,
    )
    return recommended or available


def technique_description(
    technique_name: str,
    registries: dict[str, dict[str, Any]],
) -> str:
    """Return a registry technique description."""
    technique = get_registry_entry(
        registries["techniques"],
        "techniques",
        technique_name,
    )
    return str(technique.get("description") or "Custom RAG technique")


def technique_required_assets(
    technique_name: str,
    registries: dict[str, dict[str, Any]],
) -> list[str]:
    """Return readable required asset labels for a technique."""
    return [format_asset_label(asset) for asset in get_required_assets(technique_name, registries)]


def format_recommendations(values: list[str]) -> str:
    """Return a compact display string for registry recommendations."""
    return ", ".join(values) if values else "No registry recommendations."


def format_asset_label(asset: str) -> str:
    """Convert registry asset keys to readable labels."""
    return asset.replace("_", " ").replace("bm25", "BM25").replace("faiss", "FAISS")


def normalize_id(value: str) -> str:
    """Normalize display names and ids for registry matching."""
    return value.strip().lower().replace("_", "-").replace(" ", "-")


def normalize_file_requirement(value: str) -> str:
    """Map benchmark required files to dataset capability keys."""
    normalized = value.strip().lower()
    return {
        "corpus.jsonl": "corpus",
        "queries.jsonl": "queries",
        "qrels.tsv": "qrels",
        "retrieved_contexts.jsonl": "corpus",
        "predictions.jsonl": "answers",
    }.get(normalized, normalized)


def display_label(entry: dict[str, Any], fallback: str) -> str:
    """Return the most readable label for a registry entry."""
    return str(entry.get("display_name") or entry.get("name") or fallback)


def value_matches(value: str, candidates: list[str], entry: dict[str, Any] | None = None) -> bool:
    """Return whether a value or entry aliases match any candidate."""
    aliases = {value, normalize_id(value)}
    if entry:
        aliases.update(
            str(item)
            for item in (
                entry.get("name"),
                entry.get("dataset_id"),
                entry.get("technique_id"),
                entry.get("benchmark_id"),
                entry.get("display_name"),
                entry.get("id"),
            )
            if isinstance(item, str)
        )
        aliases.update(normalize_id(alias) for alias in list(aliases))
    candidate_aliases = set(candidates)
    candidate_aliases.update(normalize_id(candidate) for candidate in candidates)
    return bool(aliases & candidate_aliases)


def registry_value_matches(entry: dict[str, Any], candidates: list[str]) -> bool:
    """Return whether any common entry alias is in a candidate list."""
    return value_matches(
        str(entry.get("name") or entry.get("dataset_id") or entry.get("id") or ""),
        candidates,
        entry,
    )


def missing_dataset_requirements(
    dataset: dict[str, Any],
    benchmark: dict[str, Any],
) -> list[str]:
    """Return missing dataset file/field reasons for a benchmark."""
    reasons = []
    label = display_label(benchmark, "Benchmark")
    required_files = {normalize_file_requirement(value) for value in list_field(benchmark, "required_files")}
    file_support = {
        "corpus": ("has_corpus", "corpus"),
        "queries": ("has_queries", "queries"),
        "qrels": ("has_qrels", "qrels"),
    }
    for requirement in required_files:
        if requirement in file_support:
            field, display = file_support[requirement]
            if not bool(dataset.get(field, False)):
                reasons.append(f"{label} requires {display}, but the dataset does not provide it.")

    required_fields = benchmark.get("required_fields", {})
    if isinstance(required_fields, dict):
        query_fields = required_fields.get("queries.jsonl", [])
        if isinstance(query_fields, list):
            field_support = {
                "reference_answer": ("has_reference_answers", "reference answers"),
                "choices": ("has_options", "answer options"),
                "correct_answer": ("has_options", "correct answer labels"),
                "supporting_facts": ("has_supporting_facts", "supporting facts"),
                "citations": ("has_citations", "citations"),
            }
            for field, (dataset_key, label_text) in field_support.items():
                if field in query_fields and not bool(dataset.get(dataset_key, False)):
                    reasons.append(
                        f"{label} requires {label_text}, but the dataset does not provide them."
                    )
    return reasons


def unique(values: list[str]) -> list[str]:
    """Return values with duplicates removed while preserving order."""
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result
