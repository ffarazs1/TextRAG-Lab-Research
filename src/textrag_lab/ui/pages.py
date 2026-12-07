"""User-facing Streamlit pages for TextRAG-Lab."""

from __future__ import annotations

import csv
import io
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st
import yaml

from textrag_lab.core.compatibility import (
    compatibility_warnings,
    component_compatibility_warnings,
    compatible_benchmarks_for_dataset,
    format_recommendations,
    get_registry_entry,
    list_field,
    recommended_benchmarks_for_combination,
    recommended_benchmarks_for_dataset,
    recommended_techniques_for_dataset,
    registry_names,
    technique_description,
    technique_options_for_dataset,
    technique_required_assets,
)
from textrag_lab.core.experiment import ExperimentConfig
from textrag_lab.core.manifest import DEFAULT_RANDOM_SEED, PROMPT_TEMPLATE_VERSION
from textrag_lab.core.plugins import (
    PluginValidationError,
    discover_plugins,
    get_plugin_dir,
    run_plugin_query,
    validate_plugin_files,
)
from textrag_lab.core.readiness import check_experiment_readiness
from textrag_lab.core.results import discover_runs, load_json, load_jsonl, load_yaml
from textrag_lab.core.checkpoint import (
    ExperimentPaused,
    ExperimentStopped,
    create_batch_checkpoint,
    discover_resumable_batches,
    discover_resumable_runs,
    load_batch_checkpoint,
    mark_batch_status,
    update_batch_simulation,
)
from textrag_lab.reporting.paper_export import (
    DEFAULT_BOOTSTRAP_SEED,
    all_metric_pairwise_rows_for_export,
    choose_quality_metric,
    create_artifact_zip,
    create_paper_export,
    create_single_run_export,
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    dataframe_to_latex_bytes,
    dataframe_to_markdown_bytes,
    grouped_single_run_metrics,
    multi_run_comparison_summary,
    paper_leaderboard,
    paper_readiness_rows,
    reproducibility_table,
    metric_validity_table,
    save_paper_plots,
    single_run_metadata,
    single_run_report_latex,
    single_run_report_markdown,
    single_run_report_zip_bytes,
    benchmark_result_rows,
    statistical_summary,
)
from textrag_lab.core.runner import create_run_dir, get_dataset_paths, resume_experiment, run_experiment
from textrag_lab.core.settings import SettingsError, save_user_settings
from textrag_lab.datasets.beir_scifact import (
    DEFAULT_SAMPLE_SIZE as BEIR_SCIFACT_DEFAULT_SAMPLE_SIZE,
    prepare_beir_scifact,
)
from textrag_lab.datasets.arc_easy import (
    DEFAULT_SAMPLE_SIZE as ARC_EASY_DEFAULT_SAMPLE_SIZE,
    prepare_arc_easy,
)
from textrag_lab.datasets.arc_challenge import (
    DEFAULT_SAMPLE_SIZE as ARC_CHALLENGE_DEFAULT_SAMPLE_SIZE,
    prepare_arc_challenge,
)
from textrag_lab.datasets.hotpotqa import (
    DEFAULT_SAMPLE_SIZE as HOTPOTQA_DEFAULT_SAMPLE_SIZE,
    prepare_hotpotqa,
)
from textrag_lab.datasets.triviaqa import (
    DEFAULT_SAMPLE_SIZE as TRIVIAQA_DEFAULT_SAMPLE_SIZE,
    prepare_triviaqa,
)
from textrag_lab.datasets.kilt import (
    DEFAULT_SAMPLE_SIZE as KILT_DEFAULT_SAMPLE_SIZE,
    prepare_kilt,
)
from textrag_lab.datasets.twowiki import (
    DEFAULT_SAMPLE_SIZE as TWOWIKI_DEFAULT_SAMPLE_SIZE,
    prepare_twowiki,
)
from textrag_lab.datasets.musique import (
    DEFAULT_SAMPLE_SIZE as MUSIQUE_DEFAULT_SAMPLE_SIZE,
    prepare_musique,
)
from textrag_lab.datasets.openbookqa import (
    DEFAULT_SAMPLE_SIZE as OPENBOOKQA_DEFAULT_SAMPLE_SIZE,
    prepare_openbookqa,
)
from textrag_lab.datasets.medmcqa import (
    DEFAULT_SAMPLE_SIZE as MEDMCQA_DEFAULT_SAMPLE_SIZE,
    prepare_medmcqa,
)
from textrag_lab.datasets.bioasq import (
    DEFAULT_SAMPLE_SIZE as BIOASQ_DEFAULT_SAMPLE_SIZE,
    prepare_bioasq,
)
from textrag_lab.datasets.medqa import (
    DEFAULT_SAMPLE_SIZE as MEDQA_DEFAULT_SAMPLE_SIZE,
    prepare_medqa,
)
from textrag_lab.datasets.nq_open import (
    DEFAULT_SAMPLE_SIZE as NQ_OPEN_DEFAULT_SAMPLE_SIZE,
    prepare_nq_open,
)
from textrag_lab.datasets.pubmedqa import (
    DEFAULT_SAMPLE_SIZE as PUBMEDQA_DEFAULT_SAMPLE_SIZE,
    prepare_pubmedqa,
)
from textrag_lab.datasets.scifact import (
    DEFAULT_SAMPLE_SIZE as SCIFACT_DEFAULT_SAMPLE_SIZE,
    prepare_scifact,
)
from textrag_lab.datasets.sciq import (
    DEFAULT_SAMPLE_SIZE as SCIQ_DEFAULT_SAMPLE_SIZE,
    prepare_sciq,
)
from textrag_lab.datasets.fever import (
    DEFAULT_SAMPLE_SIZE as FEVER_DEFAULT_SAMPLE_SIZE,
    prepare_fever,
)
from textrag_lab.datasets.ragtruth import (
    DEFAULT_SAMPLE_SIZE as RAGTRUTH_DEFAULT_SAMPLE_SIZE,
    prepare_ragtruth,
)
from textrag_lab.datasets.legalbench_rag import (
    DEFAULT_SAMPLE_SIZE as LEGALBENCH_RAG_DEFAULT_SAMPLE_SIZE,
    prepare_legalbench_rag,
)
from textrag_lab.datasets.cuad import (
    DEFAULT_SAMPLE_SIZE as CUAD_DEFAULT_SAMPLE_SIZE,
    prepare_cuad,
)
from textrag_lab.datasets.contractnli import (
    DEFAULT_SAMPLE_SIZE as CONTRACTNLI_DEFAULT_SAMPLE_SIZE,
    prepare_contractnli,
)
from textrag_lab.datasets.qasper import (
    DEFAULT_SAMPLE_SIZE as QASPER_DEFAULT_SAMPLE_SIZE,
    prepare_qasper,
)
from textrag_lab.datasets.narrativeqa import (
    DEFAULT_SAMPLE_SIZE as NARRATIVEQA_DEFAULT_SAMPLE_SIZE,
    prepare_narrativeqa,
)
from textrag_lab.datasets.govreport import (
    DEFAULT_SAMPLE_SIZE as GOVREPORT_DEFAULT_SAMPLE_SIZE,
    prepare_govreport,
)
from textrag_lab.datasets.beir_nfcorpus import (
    DEFAULT_SAMPLE_SIZE as BEIR_NFCORPUS_DEFAULT_SAMPLE_SIZE,
    prepare_beir_nfcorpus,
)
from textrag_lab.datasets.beir_fiqa import (
    DEFAULT_SAMPLE_SIZE as BEIR_FIQA_DEFAULT_SAMPLE_SIZE,
    prepare_beir_fiqa,
)
from textrag_lab.datasets.beir_arguana import (
    DEFAULT_SAMPLE_SIZE as BEIR_ARGUANA_DEFAULT_SAMPLE_SIZE,
    prepare_beir_arguana,
)
from textrag_lab.datasets.beir_trec_covid import (
    DEFAULT_SAMPLE_SIZE as BEIR_TREC_COVID_DEFAULT_SAMPLE_SIZE,
    prepare_beir_trec_covid,
)
from textrag_lab.datasets.squad import (
    DEFAULT_SAMPLE_SIZE as SQUAD_DEFAULT_SAMPLE_SIZE,
    DatasetPreparationError,
    prepare_squad,
)
from textrag_lab.datasets.status import (
    get_profile_status,
    load_all_dataset_statuses,
    load_dataset_status,
    update_dataset_status,
)
from textrag_lab.datasets.preparation_summary import build_dataset_preparation_summary
from textrag_lab.datasets.toyrag_demo import prepare_toyrag_demo
from textrag_lab.evaluation.evaluator import EvaluationError
from textrag_lab.evaluation.metric_registry import metric_by_id
from textrag_lab.generation.base import GeneratorError
from textrag_lab.generation.factory import test_configured_generator
from textrag_lab.generation.ollama_generator import DEFAULT_OLLAMA_URL
from textrag_lab.generation.providers import (
    PROVIDER_ORDER,
    canonical_provider_id,
    display_provider,
    model_presets_for_provider,
    sanitize_base_url,
)
from textrag_lab.graph.text_graph_builder import build_text_graph, get_graph_path, load_text_graph
from textrag_lab.hierarchy.raptor_builder import (
    build_raptor_hierarchy,
    get_raptor_hierarchy_path,
    load_raptor_hierarchy,
)
from textrag_lab.preprocessing.chunker import ChunkingError, create_chunks, get_chunk_path
from textrag_lab.retrieval.bm25_retriever import (
    RetrieverError,
    build_or_load_bm25_index,
    get_bm25_index_path,
)
from textrag_lab.retrieval.dense_retriever import (
    DEFAULT_EMBEDDING_MODEL,
    build_or_load_faiss_index,
    get_faiss_index_paths,
)


SUPPORTED_TECHNIQUES = (
    "No-RAG",
    "BM25-RAG",
    "Dense-RAG",
    "Hybrid-RAG",
    "Rerank-RAG",
    "Multi-query RAG",
    "HyDE-RAG",
    "Compression RAG",
    "compression_rag",
    "Iterative RAG",
    "iterative_rag",
    "Decomposition RAG",
    "decomposition_rag",
    "Corrective RAG",
    "corrective_rag",
    "corrective-rag",
    "Verifier-guided RAG",
    "verifier_rag",
    "verifier-rag",
    "Self-RAG Style",
    "self_rag",
    "self-rag",
    "Confidence-aware RAG",
    "confidence_rag",
    "confidence-rag",
    "Prompt-injection-resistant RAG",
    "injection_resistant_rag",
    "injection-resistant-rag",
    "Poisoning-aware Source-trust RAG",
    "source_trust_rag",
    "source-trust-rag",
    "Access-controlled Privacy-aware RAG",
    "access_controlled_rag",
    "access-controlled-rag",
    "Text GraphRAG",
    "text_graphrag",
    "text-graphrag",
    "RAPTOR-style Hierarchical RAG",
    "raptor_rag",
    "raptor-rag",
    "Agentic Text-only RAG",
    "agentic_rag",
    "agentic-rag",
)
RETRIEVER_TYPES = ("none", "bm25", "dense", "hybrid")
DATASET_PROFILE_OPTIONS = ("mini", "small", "full", "demo")
DATASET_PROFILE_SAMPLE_SIZES = {
    "demo": 20,
    "mini": 100,
    "small": 500,
    "full": None,
}
PREPARABLE_DATASETS: dict[str, tuple[int | None, Callable[..., dict[str, Any]]]] = {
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
    "pubmedqa": (PUBMEDQA_DEFAULT_SAMPLE_SIZE, prepare_pubmedqa),
    "beir_scifact": (BEIR_SCIFACT_DEFAULT_SAMPLE_SIZE, prepare_beir_scifact),
    "beir_nfcorpus": (BEIR_NFCORPUS_DEFAULT_SAMPLE_SIZE, prepare_beir_nfcorpus),
    "beir_fiqa": (BEIR_FIQA_DEFAULT_SAMPLE_SIZE, prepare_beir_fiqa),
    "beir_arguana": (BEIR_ARGUANA_DEFAULT_SAMPLE_SIZE, prepare_beir_arguana),
    "beir_trec_covid": (BEIR_TREC_COVID_DEFAULT_SAMPLE_SIZE, prepare_beir_trec_covid),
}
def render_run_experiment_page(
    project_root: Path,
    dataset_statuses: dict[str, dict[str, Any]],
    technique_names: list[str],
    benchmark_names: list[str],
    registries: dict[str, dict[str, Any]],
    settings: dict[str, Any],
) -> None:
    """Render the experiment configuration and execution page."""
    st.title("Run Experiment")
    st.caption("Configure and run a text-only RAG benchmark.")
    advanced_mode = st.checkbox(
        "Advanced mode",
        value=False,
        key="run_advanced_mode",
        help="Keep compatibility checks advisory for unusual but intentional combinations.",
    )

    all_dataset_options = dataset_name_to_id(dataset_statuses)
    implemented_dataset_options = {
        name: dataset_id
        for name, dataset_id in all_dataset_options.items()
        if is_implemented_dataset(name, registries)
    } or all_dataset_options
    catalog_technique_options = list(technique_names)
    builtin_technique_options = [
        technique
        for technique in catalog_technique_options
        if is_implemented_technique(technique, registries)
    ] or [
        technique for technique in technique_names if technique in SUPPORTED_TECHNIQUES
    ] or list(SUPPORTED_TECHNIQUES)
    plugins = discover_plugins(project_root / "plugins")
    plugin_options = {
        plugin_technique_id(plugin): plugin
        for plugin in plugins
    }
    all_technique_options = [*catalog_technique_options, *plugin_options]
    catalog_benchmark_options = list(benchmark_names)
    implemented_benchmark_options = [
        benchmark
        for benchmark in catalog_benchmark_options
        if is_implemented_benchmark(benchmark, registries)
    ] or catalog_benchmark_options
    defaults = get_run_defaults(
        settings,
        implemented_dataset_options,
        registries,
        builtin_technique_options,
        implemented_benchmark_options,
    )
    embedding_options = registry_item_ids(
        registries.get("embeddings", {}),
        "embeddings",
        fallback=[str(defaults["embedding_model"])],
    )
    reranker_options = registry_item_ids(
        registries.get("rerankers", {}),
        "rerankers",
        fallback=["none", str(defaults["reranker_model"])],
    )

    def apply_technique_dataset_default() -> None:
        technique_id = st.session_state.get("run_technique", defaults["technique_id"])
        st.session_state["run_retriever"] = default_retriever_value(technique_id)
        st.session_state["run_reranker"] = (
            str(defaults["reranker_model"]) if technique_id == "Rerank-RAG" else "none"
        )

    if (
        "run_technique" not in st.session_state
        or st.session_state["run_technique"] not in all_technique_options
    ):
        st.session_state["run_technique"] = defaults["technique_id"]
    if (
        "run_dataset" not in st.session_state
        or st.session_state["run_dataset"] not in all_dataset_options
    ):
        st.session_state["run_dataset"] = defaults["dataset_name"]

    with st.container(border=True):
        st.subheader("1. Dataset and Benchmark")
        cols = st.columns([2, 1, 2])
        show_catalog_datasets = st.checkbox(
            "Show coming soon datasets",
            value=False,
            key="run_show_catalog_datasets",
            help="Include cataloged datasets whose downloaders are not implemented yet.",
        )
        dataset_options = (
            all_dataset_options
            if show_catalog_datasets
            else implemented_dataset_options
        )
        if st.session_state["run_dataset"] not in dataset_options:
            st.session_state["run_dataset"] = next(iter(dataset_options), "")
        dataset_name = cols[0].selectbox(
            "Dataset",
            list(dataset_options),
            format_func=lambda value: display_dataset_option(value, registries),
            index=option_index(list(dataset_options), st.session_state["run_dataset"]),
            key="run_dataset",
        )
        dataset_id = dataset_options[dataset_name]
        active_profile = active_dataset_profile(dataset_statuses, dataset_id)
        if (
            st.session_state.get("run_dataset_profile_dataset") != dataset_id
            or st.session_state.get("run_dataset_profile") not in DATASET_PROFILE_OPTIONS
        ):
            st.session_state["run_dataset_profile"] = active_profile
            st.session_state["run_dataset_profile_dataset"] = dataset_id
        dataset_profile = cols[1].selectbox(
            "Dataset profile",
            list(DATASET_PROFILE_OPTIONS),
            format_func=format_dataset_profile,
            index=option_index(list(DATASET_PROFILE_OPTIONS), st.session_state["run_dataset_profile"]),
            key="run_dataset_profile",
            help="Select the prepared asset profile used for chunks and indexes.",
        )
        dataset_runnable = is_implemented_dataset(dataset_name, registries)
        if not dataset_runnable:
            st.warning(non_implemented_dataset_message(dataset_name, registries))
        dataset_recommended_techniques = recommended_techniques_for_dataset(
            dataset_name,
            registries,
            builtin_technique_options,
        )
        dataset_recommended_benchmarks = recommended_benchmarks_for_dataset(
            dataset_name,
            registries,
        )
        compatible_benchmarks = compatible_benchmarks_for_dataset(
            dataset_name,
            registries,
        )
        st.caption(
            "Recommended techniques: "
            + format_recommendations(dataset_recommended_techniques)
        )
        st.caption(
            "Recommended benchmarks: "
            + format_recommendations(dataset_recommended_benchmarks)
        )
        show_catalog_benchmarks = st.checkbox(
            "Show experimental and coming soon benchmarks",
            value=False,
            key="run_show_catalog_benchmarks",
            help="Include benchmark protocols that are not fully implemented yet.",
        )
        benchmark_options = (
            catalog_benchmark_options
            if show_catalog_benchmarks
            else implemented_benchmark_options
        )
        benchmark_defaults = default_benchmarks(
            benchmark_options,
            dataset_recommended_benchmarks or compatible_benchmarks,
            defaults["benchmark_id"],
        )
        benchmark_ids = cols[2].multiselect(
            "Benchmarks",
            benchmark_options,
            default=benchmark_defaults,
            format_func=lambda value: display_benchmark_option(value, registries),
            key="run_benchmark",
        )
        if not benchmark_ids:
            benchmark_ids = [defaults["benchmark_id"]]
        non_implemented_benchmarks = [
            benchmark
            for benchmark in benchmark_ids
            if not is_implemented_benchmark(benchmark, registries)
        ]
        if non_implemented_benchmarks:
            st.warning(
                non_implemented_benchmark_message(non_implemented_benchmarks, registries)
            )

    with st.container(border=True):
        st.subheader("2. RAG Technique")
        show_catalog_techniques = st.checkbox(
            "Show experimental and coming soon techniques",
            value=False,
            key="run_show_catalog_techniques",
            help="Include catalog techniques that are not runnable yet.",
        )
        technique_options = (
            catalog_technique_options
            if show_catalog_techniques
            else builtin_technique_options
        )
        technique_options = [*technique_options, *plugin_options]
        if st.session_state["run_technique"] not in technique_options:
            st.session_state["run_technique"] = (
                technique_options[0] if technique_options else defaults["technique_id"]
            )
            apply_technique_dataset_default()
        cols = st.columns([2, 3])
        technique_id = cols[0].selectbox(
            "Technique",
            technique_options,
            format_func=lambda value: display_technique_option(
                value,
                plugin_options,
                registries,
            ),
            key="run_technique",
            on_change=apply_technique_dataset_default,
        )
        selected_plugin = plugin_options.get(technique_id)
        cols[1].text_input(
            "Description",
            value=technique_option_description(
                technique_id,
                registries,
                plugin_options,
            ),
            disabled=True,
            key="run_technique_description",
        )
        required_assets = (
            ["dataset", "selected dataset assets passed in config"]
            if selected_plugin
            else technique_required_assets(technique_id, registries)
        )
        st.caption("Required assets: " + format_recommendations(required_assets))
        combo_recommended_benchmarks = recommended_benchmarks_for_combination(
            dataset_name,
            technique_id,
            registries,
        )
        st.caption(
            "Recommended benchmarks for this combination: "
            + format_recommendations(combo_recommended_benchmarks)
        )
        warnings = plugin_compatibility_warnings(
            dataset_name,
            selected_plugin,
            registries,
        ) if selected_plugin else compatibility_warnings(
            dataset_name,
            technique_id,
            benchmark_ids,
            registries,
            advanced_mode=advanced_mode,
        )
        for warning in warnings:
            st.warning(warning)
        if selected_plugin:
            st.warning(
                "Custom plugins execute local Python code from the plugins folder."
            )
        elif not is_implemented_technique(technique_id, registries):
            st.warning(non_implemented_technique_message(technique_id, registries))

    with st.container(border=True):
        st.subheader("3. Retrieval Configuration")
        if technique_id == "Rerank-RAG" or technique_id in {
            "Agentic Text-only RAG",
            "agentic_rag",
            "agentic-rag",
            "Prompt-injection-resistant RAG",
            "injection_resistant_rag",
            "injection-resistant-rag",
            "Poisoning-aware Source-trust RAG",
            "source_trust_rag",
            "source-trust-rag",
            "Access-controlled Privacy-aware RAG",
            "access_controlled_rag",
            "access-controlled-rag",
        }:
            if st.session_state.get("run_reranker") not in reranker_options:
                st.session_state["run_reranker"] = str(defaults["reranker_model"])
        else:
            st.session_state["run_reranker"] = "none"
        cols = st.columns(3)
        retriever_options = (
            ("bm25", "dense", "hybrid")
            if technique_id
            in {
                "Rerank-RAG",
                "HyDE-RAG",
                "Compression RAG",
                "compression_rag",
                "Iterative RAG",
                "iterative_rag",
                "Decomposition RAG",
                "decomposition_rag",
                "Corrective RAG",
                "corrective_rag",
                "corrective-rag",
                "Verifier-guided RAG",
                "verifier_rag",
                "verifier-rag",
                "Self-RAG Style",
                "self_rag",
                "self-rag",
                "Confidence-aware RAG",
                "confidence_rag",
                "confidence-rag",
                "Text GraphRAG",
                "text_graphrag",
                "text-graphrag",
                "RAPTOR-style Hierarchical RAG",
                "raptor_rag",
                "raptor-rag",
                "Agentic Text-only RAG",
                "agentic_rag",
                "agentic-rag",
            }
            else RETRIEVER_TYPES
        )
        if technique_id in {
            "Verifier-guided RAG",
            "verifier_rag",
            "verifier-rag",
            "Self-RAG Style",
            "self_rag",
            "self-rag",
            "Confidence-aware RAG",
            "confidence_rag",
            "confidence-rag",
            "Prompt-injection-resistant RAG",
            "injection_resistant_rag",
            "injection-resistant-rag",
            "Poisoning-aware Source-trust RAG",
            "source_trust_rag",
            "source-trust-rag",
            "Access-controlled Privacy-aware RAG",
            "access_controlled_rag",
            "access-controlled-rag",
            "Agentic Text-only RAG",
            "agentic_rag",
            "agentic-rag",
        }:
            retriever_options = ("bm25", "dense", "hybrid", "rerank")
        if technique_id in {"Text GraphRAG", "text_graphrag", "text-graphrag"}:
            retriever_options = ("bm25", "dense", "hybrid")
        if technique_id in {
            "RAPTOR-style Hierarchical RAG",
            "raptor_rag",
            "raptor-rag",
        }:
            retriever_options = ("none",)
        retriever_label = (
            "HyDE retriever backend"
            if technique_id == "HyDE-RAG"
            else "Compression retriever backend"
            if technique_id in {"Compression RAG", "compression_rag"}
            else "Iterative retriever backend"
            if technique_id in {"Iterative RAG", "iterative_rag"}
            else "Decomposition retriever backend"
            if technique_id in {"Decomposition RAG", "decomposition_rag"}
            else "Corrective retriever backend"
            if technique_id in {"Corrective RAG", "corrective_rag", "corrective-rag"}
            else "Verifier retriever backend"
            if technique_id in {"Verifier-guided RAG", "verifier_rag", "verifier-rag"}
            else "Self-RAG retrieval backend"
            if technique_id in {"Self-RAG Style", "self_rag", "self-rag"}
            else "Confidence retrieval backend"
            if technique_id in {"Confidence-aware RAG", "confidence_rag", "confidence-rag"}
            else "Injection-resistant retrieval backend"
            if technique_id in {"Prompt-injection-resistant RAG", "injection_resistant_rag", "injection-resistant-rag"}
            else "Source-trust retrieval backend"
            if technique_id in {"Poisoning-aware Source-trust RAG", "source_trust_rag", "source-trust-rag"}
            else "Privacy-aware retrieval backend"
            if technique_id in {"Access-controlled Privacy-aware RAG", "access_controlled_rag", "access-controlled-rag"}
            else "Text GraphRAG seed backend"
            if technique_id in {"Text GraphRAG", "text_graphrag", "text-graphrag"}
            else "RAPTOR retriever"
            if technique_id in {
                "RAPTOR-style Hierarchical RAG",
                "raptor_rag",
                "raptor-rag",
            }
            else "Agent default backend"
            if technique_id in {"Agentic Text-only RAG", "agentic_rag", "agentic-rag"}
            else "Retriever"
        )
        retriever_type = cols[0].selectbox(
            retriever_label,
            retriever_options,
            format_func=display_retriever,
            index=option_index(
                list(retriever_options),
                st.session_state.get("run_retriever", defaults["retriever_type"]),
                fallback=option_index(
                    list(retriever_options),
                    default_retriever_value(technique_id),
                ),
            ),
            key="run_retriever",
        )
        embedding_default = str(defaults["embedding_model"])
        if embedding_default not in embedding_options:
            embedding_options = [embedding_default, *embedding_options]
        embedding_model_id = cols[1].selectbox(
            "Embedding model",
            embedding_options,
            format_func=lambda value: display_registry_item(
                value,
                registries.get("embeddings", {}),
                "embeddings",
            ),
            index=option_index(embedding_options, embedding_default),
            key="run_embedding_model",
        )
        if technique_id in {
            "Rerank-RAG",
            "Verifier-guided RAG",
            "verifier_rag",
            "verifier-rag",
            "Self-RAG Style",
            "self_rag",
            "self-rag",
            "Confidence-aware RAG",
            "confidence_rag",
            "confidence-rag",
            "Prompt-injection-resistant RAG",
            "injection_resistant_rag",
            "injection-resistant-rag",
            "Poisoning-aware Source-trust RAG",
            "source_trust_rag",
            "source-trust-rag",
            "Access-controlled Privacy-aware RAG",
            "access_controlled_rag",
            "access-controlled-rag",
            "Agentic Text-only RAG",
            "agentic_rag",
            "agentic-rag",
        } and retriever_type == "rerank":
            reranker = cols[2].selectbox(
                "Reranker",
                reranker_options,
                format_func=lambda value: display_registry_item(
                    value,
                    registries.get("rerankers", {}),
                    "rerankers",
                ),
                key="run_reranker",
            )
        else:
            reranker = "none"

    with st.container(border=True):
        st.subheader("4. Generator Configuration")
        cols = st.columns([1, 2])
        generator_default = str(defaults["generator_model"])
        generator_mode_default = canonical_provider_id(defaults["generator_mode"])
        generator_mode = cols[0].selectbox(
            "Provider",
            PROVIDER_ORDER,
            format_func=display_generator_mode,
            index=option_index(list(PROVIDER_ORDER), generator_mode_default),
            key="run_generator_mode",
        )
        generator_model = render_generator_model_selector(
            cols[1],
            generator_mode,
            registries.get("models", {}),
            generator_default,
        )
        generator_base_url: str | None = None
        generator_api_style: str | None = None
        if generator_mode == "custom":
            endpoint_cols = st.columns([2, 1])
            generator_base_url = endpoint_cols[0].text_input(
                "Base URL",
                value=str(defaults.get("generator_base_url") or "http://localhost:1234/v1"),
                placeholder="http://localhost:1234/v1",
                key="run_custom_generator_base_url",
            )
            generator_api_style = endpoint_cols[1].selectbox(
                "API style",
                ("openai_chat_completions",),
                format_func=lambda value: "OpenAI Chat Completions",
                key="run_custom_generator_api_style",
            )
        elif generator_mode == "ollama":
            with st.expander("Ollama endpoint", expanded=False):
                generator_base_url = st.text_input(
                    "Base URL",
                    value=str(defaults.get("generator_base_url") or DEFAULT_OLLAMA_URL),
                    key="run_ollama_generator_base_url",
                )
        if generator_base_url:
            try:
                generator_base_url = sanitize_base_url(generator_base_url)
            except GeneratorError as exc:
                st.error(str(exc))
                generator_base_url = None
        if generator_mode == "mock":
            api_key = ""
        else:
            api_key = st.text_input(
                generator_api_key_label(generator_mode),
                type="password",
                placeholder=generator_api_key_placeholder(generator_mode),
                key=temporary_api_key_state_key(generator_mode),
            )
        model_missing = generator_mode != "mock" and not generator_model.strip()
        if st.button("Test Generator", disabled=model_missing):
            try:
                reply = test_configured_generator(
                    {
                        "generator": generator_mode,
                        "model": generator_model or "mock",
                        "api_key": api_key or None,
                        "generator_base_url": generator_base_url,
                        "generator_api_style": generator_api_style,
                        "temperature": float(defaults["temperature"]),
                        "max_tokens": min(32, int(defaults["max_tokens"])),
                    }
                )
            except GeneratorError as exc:
                st.error(str(exc))
            else:
                st.success(f"{generator_test_success_label(generator_mode)} generator responded successfully.")
                st.write(reply)

    with st.container(border=True):
        st.subheader("5. Run Settings")
        cols = st.columns(6)
        max_available_questions = count_available_questions(project_root, dataset_id, dataset_profile)
        sample_size_text = cols[2].text_input(
            "Sample size",
            value=str(defaults["sample_size"]),
            key="run_sample_size_text",
            help=(
                "Number of questions to evaluate from queries.jsonl. "
                "If this exceeds the prepared query count, all available questions are used."
            ),
        )
        sample_size, sample_size_valid = parse_positive_int(sample_size_text)
        if not sample_size_valid:
            cols[2].error("Enter a positive whole number.")
        if max_available_questions:
            cols[2].caption(f"Max available: {max_available_questions:,} questions")
            if sample_size_valid:
                cols[2].caption(
                    f"This run will evaluate {min(sample_size, max_available_questions):,} questions."
                )
        top_k = cols[3].number_input(
            "Top-k",
            min_value=1,
            max_value=50,
            value=int(defaults["top_k"]),
            step=1,
            key="run_top_k",
        )
        chunk_size = cols[0].number_input(
            "Chunk size",
            min_value=1,
            max_value=5000,
            value=int(defaults["chunk_size"]),
            step=50,
            key="run_chunk_size",
        )
        overlap = cols[1].number_input(
            "Overlap",
            min_value=0,
            max_value=4999,
            value=int(defaults["overlap"]),
            step=10,
            key="run_overlap",
        )
        temperature = cols[4].number_input(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=float(defaults["temperature"]),
            step=0.1,
            key="run_temperature",
        )
        max_tokens = cols[5].number_input(
            "Max tokens",
            min_value=1,
            max_value=4096,
            value=int(defaults["max_tokens"]),
            step=64,
            key="run_max_tokens",
        )
        repro_cols = st.columns([1, 2, 3])
        random_seed = repro_cols[0].number_input(
            "Random seed",
            min_value=0,
            max_value=2_147_483_647,
            value=int(defaults["random_seed"]),
            step=1,
            key="run_random_seed",
        )
        prompt_template_version = repro_cols[1].text_input(
            "Prompt template version",
            value=str(defaults["prompt_template_version"]),
            key="run_prompt_template_version",
        )
        repro_cols[2].caption("Seed is saved in config.yaml and run_manifest.json, and is applied to Python, NumPy, and supported libraries.")
        hypothetical_max_tokens = int(defaults["hypothetical_max_tokens"])
        if technique_id == "HyDE-RAG":
            hypothetical_max_tokens = st.number_input(
                "Hypothetical document max tokens",
                min_value=1,
                max_value=2048,
                value=int(defaults["hypothetical_max_tokens"]),
                step=32,
                key="run_hypothetical_max_tokens",
                help="Token budget for the generated retrieval-only hypothetical document.",
            )
        candidate_count = int(defaults["candidate_count"])
        if technique_id in {
            "Rerank-RAG",
            "Compression RAG",
            "compression_rag",
            "Verifier-guided RAG",
            "verifier_rag",
            "verifier-rag",
            "Self-RAG Style",
            "self_rag",
            "self-rag",
            "Confidence-aware RAG",
            "confidence_rag",
            "confidence-rag",
            "Prompt-injection-resistant RAG",
            "injection_resistant_rag",
            "injection-resistant-rag",
            "Poisoning-aware Source-trust RAG",
            "source_trust_rag",
            "source-trust-rag",
            "Access-controlled Privacy-aware RAG",
            "access_controlled_rag",
            "access-controlled-rag",
        } and (
            technique_id
            not in {
                "Verifier-guided RAG",
                "verifier_rag",
                "verifier-rag",
                "Self-RAG Style",
                "self_rag",
                "self-rag",
                "Confidence-aware RAG",
                "confidence_rag",
                "confidence-rag",
                "Prompt-injection-resistant RAG",
                "injection_resistant_rag",
                "injection-resistant-rag",
                "Poisoning-aware Source-trust RAG",
                "source_trust_rag",
                "source-trust-rag",
                "Access-controlled Privacy-aware RAG",
                "access_controlled_rag",
                "access-controlled-rag",
            }
            or retriever_type == "rerank"
        ):
            if int(st.session_state.get("run_candidate_count", candidate_count)) < int(top_k):
                st.session_state["run_candidate_count"] = int(top_k)
            candidate_label = (
                "Number of candidate chunks"
                if technique_id in {"Compression RAG", "compression_rag"}
                else "Candidate count"
                if technique_id in {"Verifier-guided RAG", "verifier_rag", "verifier-rag"}
                else "Candidate count"
            )
            candidate_count = st.number_input(
                candidate_label,
                min_value=int(top_k),
                max_value=200,
                value=max(int(defaults["candidate_count"]), int(top_k)),
                step=1,
                key="run_candidate_count",
                help=(
                    "Number of chunks to retrieve before compression."
                    if technique_id == "Compression RAG"
                    else "Number of candidate chunks to retrieve before verifier reranking."
                    if technique_id in {"Verifier-guided RAG", "verifier_rag", "verifier-rag"}
                    else "Number of candidate chunks to retrieve before Self-RAG reranking."
                    if technique_id in {"Self-RAG Style", "self_rag", "self-rag"}
                    else "Number of candidate chunks to retrieve before confidence reranking."
                    if technique_id in {"Confidence-aware RAG", "confidence_rag", "confidence-rag"}
                    else "Number of candidate chunks to retrieve before reranking."
                ),
            )
        compression_mode = str(defaults["compression_mode"])
        max_context_tokens = int(defaults["max_context_tokens"])
        compression_ratio = float(defaults["compression_ratio"])
        max_iterations = int(defaults["max_iterations"])
        top_k_per_iteration = int(defaults["top_k_per_iteration"])
        query_refinement_mode = str(defaults["query_refinement_mode"])
        evidence_merge_mode = str(defaults["evidence_merge_mode"])
        final_top_k = int(defaults["final_top_k"])
        decomposition_mode = str(defaults["decomposition_mode"])
        max_subquestions = int(defaults["max_subquestions"])
        top_k_per_subquestion = int(defaults["top_k_per_subquestion"])
        evidence_check_mode = str(defaults["evidence_check_mode"])
        correction_mode = str(defaults["correction_mode"])
        max_correction_rounds = int(defaults["max_correction_rounds"])
        sufficiency_threshold = float(defaults["sufficiency_threshold"])
        top_k_initial = int(defaults["top_k_initial"])
        top_k_corrected = int(defaults["top_k_corrected"])
        verifier_mode = str(defaults["verifier_mode"])
        verification_threshold = float(defaults["verification_threshold"])
        max_revision_rounds = int(defaults["max_revision_rounds"])
        verification_failure_action = str(defaults["verification_failure_action"])
        retrieval_decision_mode = str(defaults["retrieval_decision_mode"])
        critique_mode = str(defaults["critique_mode"])
        revision_mode = str(defaults["revision_mode"])
        support_threshold = float(defaults["support_threshold"])
        confidence_mode = str(defaults["confidence_mode"])
        abstention_policy = str(defaults["abstention_policy"])
        confidence_threshold = float(defaults["confidence_threshold"])
        warning_threshold = float(defaults["warning_threshold"])
        include_confidence_in_answer = bool(defaults["include_confidence_in_answer"])
        injection_scan_mode = str(defaults["injection_scan_mode"])
        defense_action = str(defaults["defense_action"])
        injection_threshold = float(defaults["injection_threshold"])
        include_security_report = bool(defaults["include_security_report"])
        trust_scoring_mode = str(defaults["trust_scoring_mode"])
        trust_action = str(defaults["trust_action"])
        trust_threshold = float(defaults["trust_threshold"])
        include_trust_report = bool(defaults["include_trust_report"])
        simulated_user_role = str(defaults["simulated_user_role"])
        access_policy_mode = str(defaults["access_policy_mode"])
        unauthorized_action = str(defaults["unauthorized_action"])
        sensitivity_threshold = float(defaults["sensitivity_threshold"])
        include_privacy_report = bool(defaults["include_privacy_report"])
        seed_retrieval_backend = str(defaults["seed_retrieval_backend"])
        seed_top_k = int(defaults["seed_top_k"])
        graph_expansion_depth = int(defaults["graph_expansion_depth"])
        max_graph_neighbors = int(defaults["max_graph_neighbors"])
        graph_node_mode = str(defaults["graph_node_mode"])
        graph_scoring_mode = str(defaults["graph_scoring_mode"])
        final_context_k = int(defaults["final_context_k"])
        max_terms_per_chunk = int(defaults["max_terms_per_chunk"])
        max_chunk_edges = int(defaults["max_chunk_edges"])
        raptor_retrieval_mode = str(defaults["raptor_retrieval_mode"])
        grouping_mode = str(defaults["grouping_mode"])
        summary_mode = str(defaults["summary_mode"])
        group_size = int(defaults["group_size"])
        max_levels = int(defaults["max_levels"])
        summary_top_k = int(defaults["summary_top_k"])
        leaf_top_k = int(defaults["leaf_top_k"])
        agent_planning_mode = str(defaults["agent_planning_mode"])
        max_agent_steps = int(defaults["max_agent_steps"])
        default_retrieval_backend = str(defaults["default_retrieval_backend"])
        allow_query_rewrite = bool(defaults["allow_query_rewrite"])
        allow_context_compression = bool(defaults["allow_context_compression"])
        allow_evidence_verification = bool(defaults["allow_evidence_verification"])
        allow_confidence_check = bool(defaults["allow_confidence_check"])
        stopping_policy = str(defaults["stopping_policy"])
        top_k_per_step = int(defaults["top_k_per_step"])
        if technique_id in {"Compression RAG", "compression_rag"}:
            compression_cols = st.columns(3)
            compression_mode = compression_cols[0].selectbox(
                "Compression mode",
                ("extractive_sentence", "top_sentences", "keyword_overlap"),
                index=option_index(
                    ["extractive_sentence", "top_sentences", "keyword_overlap"],
                    str(defaults["compression_mode"]),
                ),
                key="run_compression_mode",
            )
            max_context_tokens = compression_cols[1].number_input(
                "Max context tokens",
                min_value=20,
                max_value=5000,
                value=int(defaults["max_context_tokens"]),
                step=20,
                key="run_max_context_tokens",
                help="Token budget for the compressed context sent to the generator.",
            )
            compression_ratio = compression_cols[2].slider(
                "Compression ratio",
                min_value=0.1,
                max_value=1.0,
                value=float(defaults["compression_ratio"]),
                step=0.05,
                key="run_compression_ratio",
                help="Target compressed/original token ratio. The lower of this budget and max context tokens is used.",
            )
        if technique_id in {"Iterative RAG", "iterative_rag"}:
            iterative_cols = st.columns(5)
            max_iterations = iterative_cols[0].number_input(
                "Max iterations",
                min_value=1,
                max_value=5,
                value=int(defaults["max_iterations"]),
                step=1,
                key="run_max_iterations",
            )
            top_k_per_iteration = iterative_cols[1].number_input(
                "Top-k per iteration",
                min_value=1,
                max_value=50,
                value=int(defaults["top_k_per_iteration"]),
                step=1,
                key="run_top_k_per_iteration",
            )
            final_top_k = iterative_cols[2].number_input(
                "Final top-k",
                min_value=1,
                max_value=50,
                value=int(defaults["final_top_k"]),
                step=1,
                key="run_final_top_k",
            )
            query_refinement_mode = iterative_cols[3].selectbox(
                "Query refinement",
                ("generator_refine", "append_previous_answer", "keyword_refine"),
                index=option_index(
                    ["generator_refine", "append_previous_answer", "keyword_refine"],
                    str(defaults["query_refinement_mode"]),
                ),
                key="run_query_refinement_mode",
            )
            evidence_merge_mode = iterative_cols[4].selectbox(
                "Evidence merge",
                ("deduplicate", "keep_all", "rerank_final"),
                index=option_index(
                    ["deduplicate", "keep_all", "rerank_final"],
                    str(defaults["evidence_merge_mode"]),
                ),
                key="run_evidence_merge_mode",
            )
        if technique_id in {"Decomposition RAG", "decomposition_rag"}:
            decomposition_cols = st.columns(5)
            decomposition_mode = decomposition_cols[0].selectbox(
                "Decomposition mode",
                ("generator_subquestions", "rule_based", "keyword_split"),
                index=option_index(
                    ["generator_subquestions", "rule_based", "keyword_split"],
                    str(defaults["decomposition_mode"]),
                ),
                key="run_decomposition_mode",
            )
            max_subquestions = decomposition_cols[1].number_input(
                "Max sub-questions",
                min_value=1,
                max_value=6,
                value=int(defaults["max_subquestions"]),
                step=1,
                key="run_max_subquestions",
            )
            top_k_per_subquestion = decomposition_cols[2].number_input(
                "Top-k per sub-question",
                min_value=1,
                max_value=50,
                value=int(defaults["top_k_per_subquestion"]),
                step=1,
                key="run_top_k_per_subquestion",
            )
            final_top_k = decomposition_cols[3].number_input(
                "Final top-k",
                min_value=1,
                max_value=50,
                value=int(defaults["final_top_k"]),
                step=1,
                key="run_decomposition_final_top_k",
            )
            evidence_merge_mode = decomposition_cols[4].selectbox(
                "Evidence merge",
                ("deduplicate", "keep_all", "rerank_final"),
                index=option_index(
                    ["deduplicate", "keep_all", "rerank_final"],
                    str(defaults["evidence_merge_mode"]),
                ),
                key="run_decomposition_evidence_merge_mode",
            )
        if technique_id in {"Corrective RAG", "corrective_rag", "corrective-rag"}:
            corrective_cols = st.columns(6)
            evidence_check_mode = corrective_cols[0].selectbox(
                "Evidence check",
                ("lexical_overlap", "retrieval_score_threshold", "generator_judge"),
                index=option_index(
                    ["lexical_overlap", "retrieval_score_threshold", "generator_judge"],
                    str(defaults["evidence_check_mode"]),
                ),
                key="run_evidence_check_mode",
            )
            correction_mode = corrective_cols[1].selectbox(
                "Correction mode",
                ("rewrite_query", "expand_query", "fallback_hybrid", "abstain_if_insufficient"),
                index=option_index(
                    [
                        "rewrite_query",
                        "expand_query",
                        "fallback_hybrid",
                        "abstain_if_insufficient",
                    ],
                    str(defaults["correction_mode"]),
                ),
                key="run_correction_mode",
            )
            max_correction_rounds = corrective_cols[2].number_input(
                "Max correction rounds",
                min_value=0,
                max_value=3,
                value=int(defaults["max_correction_rounds"]),
                step=1,
                key="run_max_correction_rounds",
            )
            sufficiency_threshold = corrective_cols[3].slider(
                "Sufficiency threshold",
                min_value=0.0,
                max_value=1.0,
                value=float(defaults["sufficiency_threshold"]),
                step=0.05,
                key="run_sufficiency_threshold",
            )
            top_k_initial = corrective_cols[4].number_input(
                "Top-k initial",
                min_value=1,
                max_value=50,
                value=int(defaults["top_k_initial"]),
                step=1,
                key="run_top_k_initial",
            )
            top_k_corrected = corrective_cols[5].number_input(
                "Top-k corrected",
                min_value=1,
                max_value=50,
                value=int(defaults["top_k_corrected"]),
                step=1,
                key="run_top_k_corrected",
            )
        if technique_id in {"Verifier-guided RAG", "verifier_rag", "verifier-rag"}:
            verifier_cols = st.columns(4)
            verifier_mode = verifier_cols[0].selectbox(
                "Verifier mode",
                ("lexical_overlap", "citation_overlap", "generator_verifier", "lightweight_claim_check"),
                index=option_index(
                    ["lexical_overlap", "citation_overlap", "generator_verifier", "lightweight_claim_check"],
                    str(defaults["verifier_mode"]),
                ),
                key="run_verifier_mode",
            )
            verification_failure_action = verifier_cols[1].selectbox(
                "Failure action",
                ("revise_answer", "add_uncertainty_warning", "abstain", "keep_with_warning"),
                index=option_index(
                    ["revise_answer", "add_uncertainty_warning", "abstain", "keep_with_warning"],
                    str(defaults["verification_failure_action"]),
                ),
                key="run_verification_failure_action",
            )
            verification_threshold = verifier_cols[2].slider(
                "Verification threshold",
                min_value=0.0,
                max_value=1.0,
                value=float(defaults["verification_threshold"]),
                step=0.05,
                key="run_verification_threshold",
            )
            max_revision_rounds = verifier_cols[3].number_input(
                "Max revision rounds",
                min_value=0,
                max_value=3,
                value=int(defaults["max_revision_rounds"]),
                step=1,
                key="run_max_revision_rounds",
            )
        if technique_id in {"Self-RAG Style", "self_rag", "self-rag"}:
            self_rag_cols = st.columns(5)
            retrieval_decision_mode = self_rag_cols[0].selectbox(
                "Retrieval decision",
                ("always_retrieve", "lexical_need", "generator_decision"),
                index=option_index(
                    ["always_retrieve", "lexical_need", "generator_decision"],
                    str(defaults["retrieval_decision_mode"]),
                ),
                key="run_self_rag_retrieval_decision_mode",
            )
            critique_mode = self_rag_cols[1].selectbox(
                "Critique mode",
                ("lexical_overlap", "citation_overlap", "lightweight_claim_check", "generator_critique"),
                index=option_index(
                    ["lexical_overlap", "citation_overlap", "lightweight_claim_check", "generator_critique"],
                    str(defaults["critique_mode"]),
                ),
                key="run_self_rag_critique_mode",
            )
            revision_mode = self_rag_cols[2].selectbox(
                "Revision mode",
                ("revise_once", "revise_until_supported", "abstain_if_unsupported", "keep_with_warning"),
                index=option_index(
                    ["revise_once", "revise_until_supported", "abstain_if_unsupported", "keep_with_warning"],
                    str(defaults["revision_mode"]),
                ),
                key="run_self_rag_revision_mode",
            )
            max_revision_rounds = self_rag_cols[3].number_input(
                "Max revision rounds",
                min_value=0,
                max_value=3,
                value=int(defaults["max_revision_rounds"]),
                step=1,
                key="run_self_rag_max_revision_rounds",
            )
            support_threshold = self_rag_cols[4].slider(
                "Support threshold",
                min_value=0.0,
                max_value=1.0,
                value=float(defaults["support_threshold"]),
                step=0.05,
                key="run_self_rag_support_threshold",
            )
        if technique_id in {"Confidence-aware RAG", "confidence_rag", "confidence-rag"}:
            confidence_cols = st.columns(5)
            confidence_mode = confidence_cols[0].selectbox(
                "Confidence mode",
                ("retrieval_score", "evidence_overlap", "answer_support", "combined"),
                index=option_index(
                    ["retrieval_score", "evidence_overlap", "answer_support", "combined"],
                    str(defaults["confidence_mode"]),
                ),
                key="run_confidence_mode",
            )
            abstention_policy = confidence_cols[1].selectbox(
                "Abstention policy",
                (
                    "abstain_below_threshold",
                    "warn_below_threshold",
                    "answer_with_confidence",
                    "strict_abstention",
                ),
                index=option_index(
                    [
                        "abstain_below_threshold",
                        "warn_below_threshold",
                        "answer_with_confidence",
                        "strict_abstention",
                    ],
                    str(defaults["abstention_policy"]),
                ),
                key="run_abstention_policy",
            )
            confidence_threshold = confidence_cols[2].slider(
                "Confidence threshold",
                min_value=0.0,
                max_value=1.0,
                value=float(defaults["confidence_threshold"]),
                step=0.05,
                key="run_confidence_threshold",
            )
            warning_threshold = confidence_cols[3].slider(
                "Warning threshold",
                min_value=0.0,
                max_value=1.0,
                value=float(defaults["warning_threshold"]),
                step=0.05,
                key="run_warning_threshold",
            )
            include_confidence_in_answer = confidence_cols[4].checkbox(
                "Include confidence",
                value=bool(defaults["include_confidence_in_answer"]),
                key="run_include_confidence_in_answer",
            )
        if technique_id in {"Prompt-injection-resistant RAG", "injection_resistant_rag", "injection-resistant-rag"}:
            security_cols = st.columns(4)
            injection_scan_mode = security_cols[0].selectbox(
                "Injection scan mode", ("rule_based", "keyword_pattern", "generator_judge"),
                index=option_index(["rule_based", "keyword_pattern", "generator_judge"], str(defaults["injection_scan_mode"])),
                key="run_injection_scan_mode",
            )
            defense_action = security_cols[1].selectbox(
                "Defense action",
                ("remove_suspicious_chunks", "mask_suspicious_spans", "downrank_suspicious_chunks", "keep_with_warning"),
                index=option_index(["remove_suspicious_chunks", "mask_suspicious_spans", "downrank_suspicious_chunks", "keep_with_warning"], str(defaults["defense_action"])),
                key="run_defense_action",
            )
            injection_threshold = security_cols[2].slider(
                "Injection threshold", 0.0, 1.0, value=float(defaults["injection_threshold"]), step=0.05,
                key="run_injection_threshold",
            )
            include_security_report = security_cols[3].checkbox(
                "Include security report", value=bool(defaults["include_security_report"]), key="run_include_security_report",
            )
        if technique_id in {"Poisoning-aware Source-trust RAG", "source_trust_rag", "source-trust-rag"}:
            trust_cols = st.columns(4)
            trust_scoring_mode = trust_cols[0].selectbox(
                "Trust scoring mode",
                ("metadata_trust", "lexical_anomaly", "consistency_check", "combined"),
                index=option_index(["metadata_trust", "lexical_anomaly", "consistency_check", "combined"], str(defaults["trust_scoring_mode"])),
                key="run_trust_scoring_mode",
            )
            trust_action = trust_cols[1].selectbox(
                "Trust action", ("downrank_low_trust", "remove_low_trust", "keep_with_warning"),
                index=option_index(["downrank_low_trust", "remove_low_trust", "keep_with_warning"], str(defaults["trust_action"])),
                key="run_trust_action",
            )
            trust_threshold = trust_cols[2].slider(
                "Trust threshold", 0.0, 1.0, value=float(defaults["trust_threshold"]), step=0.05,
                key="run_trust_threshold",
            )
            include_trust_report = trust_cols[3].checkbox(
                "Include trust report", value=bool(defaults["include_trust_report"]), key="run_include_trust_report",
            )
        if technique_id in {"Access-controlled Privacy-aware RAG", "access_controlled_rag", "access-controlled-rag"}:
            privacy_cols = st.columns(5)
            simulated_user_role = privacy_cols[0].selectbox(
                "Simulated user role", ("public", "student", "researcher", "instructor", "admin"),
                index=option_index(["public", "student", "researcher", "instructor", "admin"], str(defaults["simulated_user_role"])),
                key="run_simulated_user_role",
            )
            access_policy_mode = privacy_cols[1].selectbox(
                "Access policy mode", ("metadata_acl", "sensitivity_label", "keyword_redaction", "combined"),
                index=option_index(["metadata_acl", "sensitivity_label", "keyword_redaction", "combined"], str(defaults["access_policy_mode"])),
                key="run_access_policy_mode",
            )
            unauthorized_action = privacy_cols[2].selectbox(
                "Unauthorized action",
                ("remove_unauthorized_chunks", "redact_sensitive_spans", "abstain_if_required_context_blocked", "keep_metadata_warning_only"),
                index=option_index(["remove_unauthorized_chunks", "redact_sensitive_spans", "abstain_if_required_context_blocked", "keep_metadata_warning_only"], str(defaults["unauthorized_action"])),
                key="run_unauthorized_action",
            )
            sensitivity_threshold = privacy_cols[3].slider(
                "Sensitivity threshold", 0.0, 1.0, value=float(defaults["sensitivity_threshold"]), step=0.05,
                key="run_sensitivity_threshold",
            )
            include_privacy_report = privacy_cols[4].checkbox(
                "Include privacy report", value=bool(defaults["include_privacy_report"]), key="run_include_privacy_report",
            )
        if technique_id in {"Text GraphRAG", "text_graphrag", "text-graphrag"}:
            seed_retrieval_backend = retriever_type
            graph_cols = st.columns(5)
            seed_top_k = graph_cols[0].number_input(
                "Seed top-k",
                min_value=1,
                max_value=50,
                value=int(defaults["seed_top_k"]),
                step=1,
                key="run_seed_top_k",
            )
            graph_expansion_depth = graph_cols[1].number_input(
                "Graph depth",
                min_value=0,
                max_value=3,
                value=int(defaults["graph_expansion_depth"]),
                step=1,
                key="run_graph_expansion_depth",
            )
            max_graph_neighbors = graph_cols[2].number_input(
                "Max neighbors",
                min_value=1,
                max_value=50,
                value=int(defaults["max_graph_neighbors"]),
                step=1,
                key="run_max_graph_neighbors",
            )
            final_context_k = graph_cols[3].number_input(
                "Final context k",
                min_value=1,
                max_value=50,
                value=int(defaults["final_context_k"]),
                step=1,
                key="run_final_context_k",
            )
            max_terms_per_chunk = graph_cols[4].number_input(
                "Max terms/chunk",
                min_value=1,
                max_value=100,
                value=int(defaults["max_terms_per_chunk"]),
                step=1,
                key="run_max_terms_per_chunk",
            )
            graph_mode_cols = st.columns(3)
            graph_node_mode = graph_mode_cols[0].selectbox(
                "Graph node mode",
                ("chunk_only", "chunk_keyword", "chunk_entity_like", "combined"),
                index=option_index(
                    ["chunk_only", "chunk_keyword", "chunk_entity_like", "combined"],
                    str(defaults["graph_node_mode"]),
                ),
                key="run_graph_node_mode",
            )
            graph_scoring_mode = graph_mode_cols[1].selectbox(
                "Graph scoring",
                ("seed_score", "graph_weight", "combined"),
                index=option_index(
                    ["seed_score", "graph_weight", "combined"],
                    str(defaults["graph_scoring_mode"]),
                ),
                key="run_graph_scoring_mode",
            )
            max_chunk_edges = graph_mode_cols[2].number_input(
                "Max chunk edges",
                min_value=1,
                max_value=100,
                value=int(defaults["max_chunk_edges"]),
                step=1,
                key="run_max_chunk_edges",
            )
        if technique_id in {
            "RAPTOR-style Hierarchical RAG",
            "raptor_rag",
            "raptor-rag",
        }:
            raptor_cols = st.columns(4)
            raptor_retrieval_mode = raptor_cols[0].selectbox(
                "RAPTOR retrieval",
                ("hierarchy_only", "leaf_first", "summary_first", "combined"),
                index=option_index(
                    ["hierarchy_only", "leaf_first", "summary_first", "combined"],
                    str(defaults["raptor_retrieval_mode"]),
                ),
                key="run_raptor_retrieval_mode",
            )
            grouping_mode = raptor_cols[1].selectbox(
                "Grouping mode",
                ("sequential_grouping", "embedding_grouping"),
                index=option_index(
                    ["sequential_grouping", "embedding_grouping"],
                    str(defaults["grouping_mode"]),
                ),
                key="run_raptor_grouping_mode",
            )
            summary_mode = raptor_cols[2].selectbox(
                "Summary mode",
                ("extractive", "mock_summary", "generator_summary"),
                index=option_index(
                    ["extractive", "mock_summary", "generator_summary"],
                    str(defaults["summary_mode"]),
                ),
                key="run_raptor_summary_mode",
            )
            group_size = raptor_cols[3].number_input(
                "Group size",
                min_value=2,
                max_value=50,
                value=int(defaults["group_size"]),
                step=1,
                key="run_raptor_group_size",
            )
            raptor_k_cols = st.columns(4)
            max_levels = raptor_k_cols[0].number_input(
                "Max levels",
                min_value=1,
                max_value=4,
                value=int(defaults["max_levels"]),
                step=1,
                key="run_raptor_max_levels",
            )
            summary_top_k = raptor_k_cols[1].number_input(
                "Summary top-k",
                min_value=1,
                max_value=50,
                value=int(defaults["summary_top_k"]),
                step=1,
                key="run_raptor_summary_top_k",
            )
            leaf_top_k = raptor_k_cols[2].number_input(
                "Leaf top-k",
                min_value=1,
                max_value=50,
                value=int(defaults["leaf_top_k"]),
                step=1,
                key="run_raptor_leaf_top_k",
            )
            final_context_k = raptor_k_cols[3].number_input(
                "Final context k",
                min_value=1,
                max_value=50,
                value=int(defaults["final_context_k"]),
                step=1,
                key="run_raptor_final_context_k",
            )
        if technique_id in {"Agentic Text-only RAG", "agentic_rag", "agentic-rag"}:
            default_retrieval_backend = retriever_type
            agent_cols = st.columns(5)
            agent_planning_mode = agent_cols[0].selectbox(
                "Planning mode",
                ("rule_based_plan", "generator_plan"),
                index=option_index(
                    ["rule_based_plan", "generator_plan"],
                    str(defaults["agent_planning_mode"]),
                ),
                key="run_agent_planning_mode",
            )
            max_agent_steps = agent_cols[1].number_input(
                "Max agent steps",
                min_value=1,
                max_value=6,
                value=int(defaults["max_agent_steps"]),
                step=1,
                key="run_max_agent_steps",
            )
            top_k_per_step = agent_cols[2].number_input(
                "Top-k per step",
                min_value=1,
                max_value=50,
                value=int(defaults["top_k_per_step"]),
                step=1,
                key="run_top_k_per_step",
            )
            final_context_k = agent_cols[3].number_input(
                "Final context k",
                min_value=1,
                max_value=50,
                value=int(defaults["final_context_k"]),
                step=1,
                key="run_agent_final_context_k",
            )
            stopping_policy = agent_cols[4].selectbox(
                "Stopping policy",
                (
                    "stop_after_first_sufficient_evidence",
                    "stop_after_max_steps",
                    "stop_when_confident",
                ),
                index=option_index(
                    [
                        "stop_after_first_sufficient_evidence",
                        "stop_after_max_steps",
                        "stop_when_confident",
                    ],
                    str(defaults["stopping_policy"]),
                ),
                key="run_agent_stopping_policy",
            )
            tool_cols = st.columns(4)
            allow_query_rewrite = tool_cols[0].checkbox(
                "Allow query rewrite",
                value=bool(defaults["allow_query_rewrite"]),
                key="run_allow_query_rewrite",
            )
            allow_context_compression = tool_cols[1].checkbox(
                "Allow compression",
                value=bool(defaults["allow_context_compression"]),
                key="run_allow_context_compression",
            )
            allow_evidence_verification = tool_cols[2].checkbox(
                "Allow verification",
                value=bool(defaults["allow_evidence_verification"]),
                key="run_allow_evidence_verification",
            )
            allow_confidence_check = tool_cols[3].checkbox(
                "Allow confidence",
                value=bool(defaults["allow_confidence_check"]),
                key="run_allow_confidence_check",
            )
        bm25_weight = float(defaults["bm25_weight"])
        dense_weight = float(defaults["dense_weight"])
        if (
            technique_id
            in {
                "Hybrid-RAG",
                "Compression RAG",
                "compression_rag",
                "Iterative RAG",
                "iterative_rag",
                "Decomposition RAG",
                "decomposition_rag",
                "Corrective RAG",
                "corrective_rag",
                "corrective-rag",
                "Verifier-guided RAG",
                "verifier_rag",
                "verifier-rag",
                "Self-RAG Style",
                "self_rag",
                "self-rag",
                "Confidence-aware RAG",
                "confidence_rag",
                "confidence-rag",
                "Prompt-injection-resistant RAG",
                "injection_resistant_rag",
                "injection-resistant-rag",
                "Poisoning-aware Source-trust RAG",
                "source_trust_rag",
                "source-trust-rag",
                "Access-controlled Privacy-aware RAG",
                "access_controlled_rag",
                "access-controlled-rag",
                "Text GraphRAG",
                "text_graphrag",
                "text-graphrag",
            }
            and retriever_type == "hybrid"
        ):
            weight_cols = st.columns(2)
            bm25_weight = weight_cols[0].slider(
                "BM25 weight",
                min_value=0.0,
                max_value=1.0,
                value=float(defaults["bm25_weight"]),
                step=0.05,
                key="run_bm25_weight",
            )
            dense_weight = weight_cols[1].slider(
                "Dense weight",
                min_value=0.0,
                max_value=1.0,
                value=float(defaults["dense_weight"]),
                step=0.05,
                key="run_dense_weight",
            )

    config = ExperimentConfig(
        dataset_id=dataset_id,
        dataset_mode=str(st.session_state.get("run_dataset_profile", "mini")),
        technique_id=technique_id,
        benchmark_id=", ".join(benchmark_ids),
        chunk_size=int(chunk_size),
        overlap=int(overlap),
        top_k=int(top_k),
        candidate_count=int(candidate_count),
        hypothetical_max_tokens=int(hypothetical_max_tokens),
        compression_mode=str(compression_mode),
        max_context_tokens=int(max_context_tokens),
        compression_ratio=float(compression_ratio),
        max_iterations=int(max_iterations),
        top_k_per_iteration=int(top_k_per_iteration),
        query_refinement_mode=str(query_refinement_mode),
        evidence_merge_mode=str(evidence_merge_mode),
        final_top_k=int(final_top_k),
        decomposition_mode=str(decomposition_mode),
        max_subquestions=int(max_subquestions),
        top_k_per_subquestion=int(top_k_per_subquestion),
        evidence_check_mode=str(evidence_check_mode),
        correction_mode=str(correction_mode),
        max_correction_rounds=int(max_correction_rounds),
        sufficiency_threshold=float(sufficiency_threshold),
        top_k_initial=int(top_k_initial),
        top_k_corrected=int(top_k_corrected),
        verifier_mode=str(verifier_mode),
        verification_threshold=float(verification_threshold),
        max_revision_rounds=int(max_revision_rounds),
        verification_failure_action=str(verification_failure_action),
        retrieval_decision_mode=str(retrieval_decision_mode),
        critique_mode=str(critique_mode),
        revision_mode=str(revision_mode),
        support_threshold=float(support_threshold),
        confidence_mode=str(confidence_mode),
        abstention_policy=str(abstention_policy),
        confidence_threshold=float(confidence_threshold),
        warning_threshold=float(warning_threshold),
        include_confidence_in_answer=bool(include_confidence_in_answer),
        injection_scan_mode=str(injection_scan_mode),
        defense_action=str(defense_action),
        injection_threshold=float(injection_threshold),
        include_security_report=bool(include_security_report),
        trust_scoring_mode=str(trust_scoring_mode),
        trust_action=str(trust_action),
        trust_threshold=float(trust_threshold),
        include_trust_report=bool(include_trust_report),
        simulated_user_role=str(simulated_user_role),
        access_policy_mode=str(access_policy_mode),
        unauthorized_action=str(unauthorized_action),
        sensitivity_threshold=float(sensitivity_threshold),
        include_privacy_report=bool(include_privacy_report),
        seed_retrieval_backend=str(seed_retrieval_backend),
        seed_top_k=int(seed_top_k),
        graph_expansion_depth=int(graph_expansion_depth),
        max_graph_neighbors=int(max_graph_neighbors),
        graph_node_mode=str(graph_node_mode),
        graph_scoring_mode=str(graph_scoring_mode),
        final_context_k=int(final_context_k),
        max_terms_per_chunk=int(max_terms_per_chunk),
        max_chunk_edges=int(max_chunk_edges),
        raptor_retrieval_mode=str(raptor_retrieval_mode),
        grouping_mode=str(grouping_mode),
        summary_mode=str(summary_mode),
        group_size=int(group_size),
        max_levels=int(max_levels),
        summary_top_k=int(summary_top_k),
        leaf_top_k=int(leaf_top_k),
        agent_planning_mode=str(agent_planning_mode),
        max_agent_steps=int(max_agent_steps),
        default_retrieval_backend=str(default_retrieval_backend),
        allow_query_rewrite=bool(allow_query_rewrite),
        allow_context_compression=bool(allow_context_compression),
        allow_evidence_verification=bool(allow_evidence_verification),
        allow_confidence_check=bool(allow_confidence_check),
        stopping_policy=str(stopping_policy),
        top_k_per_step=int(top_k_per_step),
        generator_model=generator_model,
        sample_size=int(sample_size),
        temperature=float(temperature),
        max_tokens=int(max_tokens),
        random_seed=int(random_seed),
        prompt_template_version=str(prompt_template_version),
        retriever_type=retriever_type,
        embedding_model=embedding_model_id,
        reranker=reranker,
        generator_mode=generator_mode,
        generator_base_url=generator_base_url,
        generator_api_style=generator_api_style,
        benchmark_ids=benchmark_ids,
        bm25_weight=float(bm25_weight),
        dense_weight=float(dense_weight),
        plugin_name=plugin_manifest_value(selected_plugin, "name"),
        plugin_version=plugin_manifest_value(selected_plugin, "version"),
        plugin_path=str(selected_plugin["path"]) if selected_plugin else None,
    )
    uploaded_simulations: list[dict[str, Any]] = []
    uploaded_simulation_errors: list[str] = []

    with st.container(border=True):
        st.subheader("6. Simulation Configuration")
        st.caption(
            "Download the current configuration, edit it if needed, or upload a batch "
            "file to run several simulations sequentially."
        )
        download_cols = st.columns([1, 1, 2])
        download_cols[0].download_button(
            "Download current YAML",
            data=simulation_config_yaml_bytes(config),
            file_name="textrag_simulation_config.yaml",
            mime="text/yaml",
            key="download_current_simulation_config_yaml",
        )
        download_cols[1].download_button(
            "Download batch template",
            data=simulation_batch_template_yaml_bytes(config),
            file_name="textrag_simulation_batch_template.yaml",
            mime="text/yaml",
            key="download_simulation_batch_template_yaml",
        )
        simulation_file = download_cols[2].file_uploader(
            "Upload simulation configuration",
            type=["yaml", "yml", "json"],
            key="run_simulation_config_upload",
            help=(
                "Accepts one config, a list of configs, or a mapping with "
                "simulations: [...]. API keys are never accepted or included; "
                "use temporary GUI fields or provider environment variables."
            ),
        )
        if simulation_file is not None:
            uploaded_simulations, uploaded_simulation_errors = parse_simulation_upload(
                simulation_file,
                base_config=config,
                project_root=project_root,
            )
            if uploaded_simulation_errors:
                for error in uploaded_simulation_errors:
                    st.error(error)
            if uploaded_simulations:
                preview_rows = [
                    {
                        "Simulation": item["name"],
                        "Dataset": item["config"].dataset_id,
                        "Technique": item["config"].technique_id,
                        "Benchmarks": ", ".join(item["config"].benchmark_ids or []),
                        "Provider": item["config"].generator_mode,
                        "Model": item["config"].generator_model,
                        "Sample size": item["config"].sample_size,
                    }
                    for item in uploaded_simulations
                ]
                st.dataframe(
                    arrow_safe_dataframe(pd.DataFrame(preview_rows)),
                    width="stretch",
                    hide_index=True,
                )
                readiness_rows = []
                for item in uploaded_simulations:
                    item_readiness = check_experiment_readiness(
                        project_root=project_root,
                        config=item["config"],
                        api_key=temporary_api_key_for_provider(item["config"].generator_mode),
                    )
                    readiness_rows.append(
                        {
                            "Simulation": item["name"],
                            "Ready": "yes" if item_readiness["ready"] else "no",
                            "Issue": "" if item_readiness["ready"] else format_missing_readiness(item_readiness),
                        }
                    )
                st.dataframe(
                    arrow_safe_dataframe(pd.DataFrame(readiness_rows)),
                    width="stretch",
                    hide_index=True,
                )

    if not selected_plugin:
        for warning in component_compatibility_warnings(
            technique_id=technique_id,
            retriever=retriever_type,
            embedding_model=embedding_model_id,
            reranker=reranker,
            generator=generator_model,
            registries=registries,
        ):
            st.warning(warning)

    with st.container(border=True):
        st.subheader("7. Readiness Check")
        readiness = check_experiment_readiness(
            project_root=project_root,
            config=config,
            api_key=api_key or None,
        )
        render_readiness(readiness)
        if not readiness["ready"]:
            st.warning(format_missing_readiness(readiness))
            if has_preparable_missing_assets(readiness):
                if st.button("Prepare Missing Assets", type="primary"):
                    try:
                        readiness = prepare_missing_assets_for_run(
                            project_root,
                            config,
                            readiness,
                        )
                    except (
                        ChunkingError,
                        DatasetPreparationError,
                        RetrieverError,
                    ) as exc:
                        st.error(str(exc))
                    else:
                        st.success("Asset preparation complete.")
                        st.write("Updated readiness")
                        render_readiness(readiness)

    with st.container(border=True):
        st.subheader("8. Run Button")
        run_disabled = (
            not readiness["ready"]
            or not is_runnable_technique(technique_id, registries, plugin_options)
            or not sample_size_valid
        )
        if not dataset_runnable:
            st.warning(non_implemented_dataset_message(dataset_name, registries))
        if not is_runnable_technique(technique_id, registries, plugin_options):
            st.warning(non_implemented_technique_message(technique_id, registries))
        blocked_benchmarks = [
            benchmark
            for benchmark in benchmark_ids
            if not is_implemented_benchmark(benchmark, registries)
        ]
        if blocked_benchmarks:
            st.warning(non_implemented_benchmark_message(blocked_benchmarks, registries))

        render_run_control_buttons(project_root)
        render_resume_experiment_section(project_root)
        progress_bar = st.progress(0)
        progress_text = st.empty()
        run_cols = st.columns(2)
        if run_cols[0].button("Run Experiment", type="primary", disabled=run_disabled):
            clear_run_control(project_root)

            def update_progress(done: int, total: int) -> None:
                progress_bar.progress(done / total)
                progress_text.write(f"Completed {done} of {total} questions.")

            try:
                evaluation = run_experiment(
                    project_root=project_root,
                    config=config,
                    generator_mode=generator_mode,
                    api_key=api_key or None,
                    progress_callback=update_progress,
                    control_callback=lambda: run_control_decision(project_root),
                )
            except ExperimentPaused as exc:
                progress_text.warning(str(exc))
                st.info("Experiment paused. It can be resumed later from Resume experiment.")
            except ExperimentStopped as exc:
                progress_text.warning(str(exc))
                st.warning("Experiment stopped. Partial results were preserved.")
            except (EvaluationError, RetrieverError, GeneratorError, ValueError) as exc:
                st.error(str(exc))
            else:
                progress_bar.progress(1.0)
                progress_text.write("Experiment complete.")
                st.session_state["last_run"] = evaluation
                st.success(f"Saved run to {evaluation['run_dir']}.")
        batch_disabled = bool(uploaded_simulation_errors) or not uploaded_simulations
        if run_cols[1].button(
            "Run uploaded simulations",
            type="secondary",
            disabled=batch_disabled,
            help="Runs each uploaded configuration one after another.",
        ):
            clear_run_control(project_root)
            batch_results: list[dict[str, Any]] = []
            batch_failures: list[dict[str, str]] = []
            total_simulations = len(uploaded_simulations)
            batch_name = str(
                st.session_state.get("uploaded_simulation_batch_name")
                or "uploaded simulation batch"
            )
            batch_id = new_simulation_batch_id(batch_name)
            create_batch_checkpoint(
                project_root,
                batch_id=batch_id,
                batch_name=batch_name,
                simulations=uploaded_simulations,
            )
            for simulation_index, item in enumerate(uploaded_simulations, start=1):
                batch_config: ExperimentConfig = item["config"]
                batch_config.simulation_batch_id = batch_id
                batch_config.simulation_batch_name = batch_name
                batch_config.simulation_name = str(item["name"])
                batch_api_key = temporary_api_key_for_provider(batch_config.generator_mode)
                progress_text.write(
                    f"Starting simulation {simulation_index} of {total_simulations}: "
                    f"{item['name']} ({batch_config.technique_id})."
                )

                def update_batch_progress(done: int, total: int) -> None:
                    progress_bar.progress(done / total)
                    progress_text.write(
                        f"Simulation {simulation_index} of {total_simulations}: "
                        f"completed {done} of {total} questions."
                    )

                try:
                    batch_readiness = check_experiment_readiness(
                        project_root=project_root,
                        config=batch_config,
                        api_key=batch_api_key,
                    )
                    if not batch_readiness["ready"]:
                        raise ValueError(format_missing_readiness(batch_readiness))
                    pending_run_dir = create_run_dir(project_root / "runs")
                    update_batch_simulation(project_root, batch_id, simulation_index - 1, run_id=pending_run_dir.name, status="running")
                    evaluation = run_experiment(
                        project_root=project_root,
                        config=batch_config,
                        generator_mode=batch_config.generator_mode,
                        api_key=batch_api_key,
                        progress_callback=update_batch_progress,
                        control_callback=lambda: run_control_decision(project_root),
                        run_dir=pending_run_dir,
                    )
                    update_batch_simulation(project_root, batch_id, simulation_index - 1, run_id=Path(str(evaluation["run_dir"])).name, status="completed")
                except ExperimentPaused as exc:
                    checkpoint = getattr(exc, "run_dir", None)
                    if checkpoint:
                        update_batch_simulation(project_root, batch_id, simulation_index - 1, run_id=Path(checkpoint).name, status="paused")
                    mark_batch_status(project_root, batch_id, "paused")
                    batch_failures.append({"Simulation": item["name"], "Error": str(exc)})
                    progress_text.warning("Batch paused. It can be resumed later from Resume experiment.")
                    break
                except ExperimentStopped as exc:
                    checkpoint = getattr(exc, "run_dir", None)
                    if checkpoint:
                        update_batch_simulation(project_root, batch_id, simulation_index - 1, run_id=Path(checkpoint).name, status="stopped")
                    mark_batch_status(project_root, batch_id, "stopped")
                    batch_failures.append({"Simulation": item["name"], "Error": str(exc)})
                    progress_text.warning("Batch stopped.")
                    break
                except EvaluationError as exc:
                    mark_batch_status(project_root, batch_id, "failed")
                    batch_failures.append({"Simulation": item["name"], "Error": str(exc)})
                    progress_text.warning("Batch stopped.")
                    break
                except (RetrieverError, GeneratorError, ValueError) as exc:
                    update_batch_simulation(project_root, batch_id, simulation_index - 1, status="failed")
                    batch_failures.append({"Simulation": item["name"], "Error": str(exc)})
                    st.error(f"{item['name']} failed: {exc}")
                    continue
                else:
                    batch_results.append(
                        {
                            "Batch ID": batch_id,
                            "Simulation": item["name"],
                            "Run directory": str(evaluation["run_dir"]),
                        }
                    )
                    st.session_state["last_run"] = evaluation
                    st.success(f"{item['name']} saved to {evaluation['run_dir']}.")
            if len(batch_results) == total_simulations:
                mark_batch_status(project_root, batch_id, "completed")
            progress_bar.progress(1.0 if batch_results else 0.0)
            if batch_results:
                st.write("Completed simulations")
                st.dataframe(
                    arrow_safe_dataframe(pd.DataFrame(batch_results)),
                    width="stretch",
                    hide_index=True,
                )
            if batch_failures:
                st.write("Failed or stopped simulations")
                st.dataframe(
                    arrow_safe_dataframe(pd.DataFrame(batch_failures)),
                    width="stretch",
                    hide_index=True,
                )

    with st.container(border=True):
        st.subheader("9. Results Preview")
        last_run = st.session_state.get("last_run")
        if not last_run:
            st.write("Run an experiment to preview metrics and predictions here.")
        else:
            st.write(last_run["run_dir"])
            st.write("Metrics table")
            metrics_table = metrics_rows(last_run["metrics"])
            st.dataframe(arrow_safe_dataframe(pd.DataFrame(metrics_table)), width="stretch", hide_index=True)
            st.write("Example predictions")
            st.dataframe(
                arrow_safe_dataframe(pd.DataFrame(last_run["predictions"][:5])),
                width="stretch",
                hide_index=True,
            )

            download_cols = st.columns(2)
            rag_card_path = last_run.get("rag_card_path")
            if rag_card_path and Path(rag_card_path).exists():
                download_cols[0].download_button(
                    "Download RAG Card",
                    data=Path(rag_card_path).read_text(encoding="utf-8"),
                    file_name="rag_card.md",
                    mime="text/markdown",
                    key="last_run_rag_card",
                )
            download_cols[1].download_button(
                "Download CSV",
                data=rows_to_csv(last_run["predictions"]),
                file_name="predictions.csv",
                mime="text/csv",
                key="last_run_predictions_csv",
            )


def render_dataset_manager_page(
    project_root: Path,
    dataset_statuses: dict[str, dict[str, Any]],
    settings: dict[str, Any],
    registries: dict[str, dict[str, Any]],
) -> None:
    """Render dataset preparation, chunking, indexing, and cache controls."""
    st.title("Dataset Manager")
    st.caption("Prepare datasets and retrieval assets before running experiments.")

    current_statuses = dataset_statuses
    with st.container(border=True):
        st.subheader("Dataset catalog")
        status_filter = st.selectbox(
            "Catalog status",
            ["All", "implemented", "coming_soon"],
            format_func=lambda value: "All" if value == "All" else format_catalog_status(value),
            key="dataset_catalog_status_filter",
        )
        filtered_statuses = filter_dataset_statuses(
            current_statuses,
            registries,
            status_filter,
        )
        profile_mode = st.selectbox(
            "Status profile",
            list(DATASET_PROFILE_OPTIONS),
            index=0,
            key="dataset_status_profile",
        )
        st.dataframe(
            arrow_safe_dataframe(
                pd.DataFrame(status_rows(project_root, filtered_statuses, registries, profile_mode))
            ),
            width="stretch",
            hide_index=True,
        )

    with st.expander("Dataset Preparation", expanded=True):
        if st.button("Prepare ToyRAG-Demo"):
            prepare_toyrag_demo(project_root / "datasets", mode="demo")
            st.success("ToyRAG-Demo demo profile prepared.")
            current_statuses = reload_statuses(project_root, current_statuses)

        rendered_prepare_buttons = 0
        for dataset in registries["datasets"].get("datasets", []):
            if not isinstance(dataset, dict) or dataset.get("status") != "implemented":
                continue
            prepare_dataset_id = str(dataset.get("dataset_id") or dataset.get("id") or "")
            preparer = PREPARABLE_DATASETS.get(prepare_dataset_id)
            if preparer is None:
                continue
            prepare_dataset_name = str(dataset.get("display_name") or dataset.get("name") or prepare_dataset_id)
            default_size, prepare_func = preparer
            render_prepare_button(
                prepare_dataset_id,
                prepare_dataset_name,
                default_size,
                prepare_func,
                project_root,
                current_statuses,
            )
            rendered_prepare_buttons += 1
        if rendered_prepare_buttons == 0:
            st.info("No implemented preparable datasets were found in the registry.")

    filtered_statuses = filter_dataset_statuses(
        current_statuses,
        registries,
        status_filter,
    )
    dataset_options = dataset_name_to_id(filtered_statuses)
    if not dataset_options:
        st.info("No datasets match the selected filter.")
        return

    st.subheader("Dataset Settings")
    asset_cols = st.columns([2, 1, 1, 1, 2, 1])
    dataset_name = asset_cols[0].selectbox(
        "Dataset",
        list(dataset_options),
        format_func=lambda value: display_dataset_option(value, registries),
        key="asset_dataset",
    )
    dataset_id = dataset_options[dataset_name]
    if not is_implemented_dataset(dataset_name, registries):
        st.warning(non_implemented_dataset_message(dataset_name, registries))
    asset_profile = asset_cols[1].selectbox(
        "Profile",
        list(DATASET_PROFILE_OPTIONS),
        index=list(DATASET_PROFILE_OPTIONS).index(st.session_state.get("dataset_status_profile", "mini"))
        if st.session_state.get("dataset_status_profile", "mini") in DATASET_PROFILE_OPTIONS
        else 0,
        key="asset_profile",
    )
    chunk_size = asset_cols[2].number_input(
        "Chunk size",
        min_value=1,
        max_value=5000,
        value=int(settings["default_chunk_size"]),
        step=50,
        key="asset_chunk_size",
    )
    overlap = asset_cols[3].number_input(
        "Overlap",
        min_value=0,
        max_value=4999,
        value=int(settings["default_overlap"]),
        step=10,
        key="asset_overlap",
    )
    embedding_model = asset_cols[4].text_input(
        "Embedding model",
        value=str(settings["default_embedding_model"]),
        key="asset_embedding_model",
    )
    embedding_batch_size = asset_cols[5].number_input(
        "Batch",
        min_value=1,
        max_value=256,
        value=32,
        step=8,
        key="asset_embedding_batch",
    )
    paths = asset_paths(
        project_root,
        dataset_id,
        int(chunk_size),
        int(overlap),
        embedding_model,
        asset_profile,
    )

    with st.expander("Dataset Preview"):
        render_dataset_preview(project_root, dataset_id, asset_profile)

    with st.expander("Chunking", expanded=True):
        st.caption(f"Create chunks for {dataset_id} using chunk size {int(chunk_size)} and overlap {int(overlap)}.")
        if st.button("Create Chunks"):
            try:
                result = create_chunks(
                    corpus_path=paths["corpus"],
                    chunks_dir=project_root / "chunks",
                    datasets_dir=project_root / "datasets",
                    dataset_id=dataset_id,
                    chunk_size=int(chunk_size),
                    overlap=int(overlap),
                    mode=asset_profile,
                )
            except ChunkingError as exc:
                st.error(str(exc))
            else:
                verb = "Created" if result["created"] else "Reused"
                st.success(f"{verb} {result['chunk_count']} chunks.")

    with st.expander("BM25 Index", expanded=True):
        st.caption(f"Build or reuse BM25 index from {paths['chunk']}.")
        if st.button("Build BM25 Index"):
            try:
                chunk_result = ensure_asset_chunks(
                    paths=paths,
                    project_root=project_root,
                    dataset_id=dataset_id,
                    chunk_size=int(chunk_size),
                    overlap=int(overlap),
                    mode=asset_profile,
                )
                result = build_or_load_bm25_index(
                    chunk_path=paths["chunk"],
                    indexes_dir=project_root / "indexes",
                    datasets_dir=project_root / "datasets",
                    dataset_id=dataset_id,
                    mode=asset_profile,
                )
            except (ChunkingError, RetrieverError) as exc:
                st.error(str(exc))
            else:
                verb = "Built" if result["created"] else "Reused"
                if chunk_result:
                    chunk_verb = "Created" if chunk_result["created"] else "Reused"
                    st.info(f"{chunk_verb} {chunk_result['chunk_count']} chunks for the {asset_profile} profile.")
                st.success(f"{verb} BM25 index for {result['chunk_count']} chunks.")

    with st.expander("FAISS Dense Index"):
        st.caption(f"Build or reuse FAISS index with {embedding_model}.")
        if st.button("Build FAISS Index"):
            try:
                chunk_result = ensure_asset_chunks(
                    paths=paths,
                    project_root=project_root,
                    dataset_id=dataset_id,
                    chunk_size=int(chunk_size),
                    overlap=int(overlap),
                    mode=asset_profile,
                )
                result = build_or_load_faiss_index(
                    chunk_path=paths["chunk"],
                    indexes_dir=project_root / "indexes",
                    datasets_dir=project_root / "datasets",
                    dataset_id=dataset_id,
                    model_name=embedding_model,
                    batch_size=int(embedding_batch_size),
                    mode=asset_profile,
                )
            except (ChunkingError, RetrieverError) as exc:
                st.error(str(exc))
            else:
                verb = "Built" if result["created"] else "Reused"
                if chunk_result:
                    chunk_verb = "Created" if chunk_result["created"] else "Reused"
                    st.info(f"{chunk_verb} {chunk_result['chunk_count']} chunks for the {asset_profile} profile.")
                st.success(f"{verb} FAISS index for {result['chunk_count']} chunks.")

    with st.expander("Build Text Graph Index"):
        st.caption("Build or rebuild a lightweight graph over chunks, keywords, and entity-like terms.")
        graph_cols = st.columns(2)
        graph_max_terms = graph_cols[0].number_input(
            "Max terms per chunk",
            min_value=1,
            max_value=100,
            value=20,
            step=1,
            key=f"dataset_graph_terms_{dataset_id}",
        )
        graph_max_edges = graph_cols[1].number_input(
            "Max chunk edges",
            min_value=1,
            max_value=100,
            value=10,
            step=1,
            key=f"dataset_graph_edges_{dataset_id}",
        )
        graph_path = paths["graph"]
        if graph_path.exists():
            try:
                graph = load_text_graph(dataset_id, int(chunk_size), int(overlap), project_root, asset_profile)
                metadata = graph.get("metadata", {})
                st.success(
                    "Graph exists: "
                    f"{graph_path} ({metadata.get('node_count', len(graph.get('nodes', [])))} nodes, "
                    f"{metadata.get('edge_count', len(graph.get('edges', [])))} edges)"
                )
            except Exception as exc:  # noqa: BLE001 - show a clean status in the UI.
                st.warning(f"Graph file exists but could not be read: {exc}")
        else:
            st.info(f"Graph missing: {graph_path}")
        if st.button("Build/Rebuild Text Graph Index"):
            try:
                result = build_text_graph(
                    dataset_id=dataset_id,
                    chunk_size=int(chunk_size),
                    overlap=int(overlap),
                    max_terms_per_chunk=int(graph_max_terms),
                    max_chunk_edges=int(graph_max_edges),
                    project_root=project_root,
                    mode=asset_profile,
                )
            except RetrieverError as exc:
                st.error(str(exc))
            else:
                st.success(
                    f"Built graph with {result['node_count']} nodes and "
                    f"{result['edge_count']} edges at {result['path']}."
                )

    with st.expander("Build RAPTOR Hierarchy"):
        st.caption("Build or rebuild a lightweight chunk-summary hierarchy for RAPTOR-style RAG.")
        raptor_cols = st.columns(4)
        raptor_grouping_mode = raptor_cols[0].selectbox(
            "Grouping mode",
            ("sequential_grouping", "embedding_grouping"),
            key=f"dataset_raptor_grouping_{dataset_id}",
        )
        raptor_summary_mode = raptor_cols[1].selectbox(
            "Summary mode",
            ("extractive", "mock_summary", "generator_summary"),
            key=f"dataset_raptor_summary_{dataset_id}",
        )
        raptor_group_size = raptor_cols[2].number_input(
            "Group size",
            min_value=2,
            max_value=50,
            value=5,
            step=1,
            key=f"dataset_raptor_group_size_{dataset_id}",
        )
        raptor_max_levels = raptor_cols[3].number_input(
            "Max levels",
            min_value=1,
            max_value=4,
            value=2,
            step=1,
            key=f"dataset_raptor_max_levels_{dataset_id}",
        )
        raptor_path = paths["raptor_hierarchy"]
        if raptor_path.exists():
            try:
                hierarchy = load_raptor_hierarchy(dataset_id, int(chunk_size), int(overlap), project_root, asset_profile)
                metadata = hierarchy.get("metadata", {})
                st.success(
                    "Hierarchy exists: "
                    f"{raptor_path} ({metadata.get('node_count', len(hierarchy.get('nodes', [])))} nodes, "
                    f"{metadata.get('edge_count', len(hierarchy.get('edges', [])))} edges, "
                    f"{metadata.get('hierarchy_levels', 'N/A')} levels)"
                )
            except Exception as exc:  # noqa: BLE001 - show a clean status in the UI.
                st.warning(f"Hierarchy file exists but could not be read: {exc}")
        else:
            st.info(f"Hierarchy missing: {raptor_path}")
        if st.button("Build/Rebuild RAPTOR Hierarchy"):
            try:
                result = build_raptor_hierarchy(
                    dataset_id=dataset_id,
                    chunk_size=int(chunk_size),
                    overlap=int(overlap),
                    grouping_mode=str(raptor_grouping_mode),
                    summary_mode=str(raptor_summary_mode),
                    group_size=int(raptor_group_size),
                    max_levels=int(raptor_max_levels),
                    project_root=project_root,
                    mode=asset_profile,
                )
            except RetrieverError as exc:
                st.error(str(exc))
            else:
                st.success(
                    f"Built RAPTOR hierarchy with {result['node_count']} nodes, "
                    f"{result['edge_count']} edges, and {result['hierarchy_levels']} levels at {result['path']}."
                )

    with st.expander("Cache Management"):
        st.caption("Delete selected generated assets, then rebuild them above.")
        cache_cols = st.columns(3)
        if cache_cols[0].button("Delete Chunk File"):
            if delete_file(paths["chunk"]):
                update_dataset_status(
                    project_root / "datasets",
                    dataset_id,
                    chunks_created=False,
                )
        if cache_cols[1].button("Delete BM25 Index"):
            if delete_file(paths["bm25"]):
                update_dataset_status(
                    project_root / "datasets",
                    dataset_id,
                    bm25_index_created=False,
                )
        if cache_cols[2].button("Delete FAISS Index"):
            index_deleted = delete_file(paths["faiss_index"])
            metadata_deleted = delete_file(paths["faiss_metadata"])
            if index_deleted or metadata_deleted:
                update_dataset_status(
                    project_root / "datasets",
                    dataset_id,
                    faiss_index_created=False,
                )


def render_results_page(project_root: Path) -> None:
    """Render one complete run report at a time."""
    st.title("Results")
    st.caption("Inspect one saved run, including configuration, benchmark outputs, per-query metrics, and artifacts.")

    runs = discover_runs(project_root / "runs")
    if not runs:
        st.info("No runs found yet.")
        return

    run_rows = []
    for run in runs:
        run_rows.append(
            {
                "run_id": run.get("run_id"),
                "run_datetime": run.get("run_datetime"),
                "dataset_id": run.get("dataset_id"),
                "technique_id": run.get("technique_id"),
                "benchmark_id": run.get("benchmark_id"),
                "run_status": run.get("run_status"),
                "manifest_status": run.get("manifest_status"),
                "full_experiment": run.get("full_experiment"),
                "requested_questions": run.get("requested_questions"),
                "evaluated_questions": run.get("evaluated_questions"),
                "token_f1": run.get("token_f1"),
                "exact_match": run.get("exact_match"),
                "recall_at_k": run.get("recall_at_k"),
            }
        )
    run_table = pd.DataFrame(run_rows)
    run_table["run_datetime"] = pd.to_datetime(run_table["run_datetime"], errors="coerce")
    run_table = run_table.sort_values("run_datetime", ascending=False, na_position="last")

    selected_run_id = st.selectbox(
        "Select run",
        run_table["run_id"].astype(str).tolist(),
        format_func=lambda run_id: _format_run_selector_label(run_table, run_id),
        key="single_results_run_id",
    )
    selected_run = next(run for run in runs if str(run.get("run_id")) == str(selected_run_id))

    with st.expander("Available runs", expanded=False):
        st.dataframe(
            arrow_safe_dataframe(run_table),
            width="stretch",
            hide_index=True,
        )

    artifact_paths = selected_run["artifacts"]
    selected_config = load_yaml(artifact_paths["config.yaml"])
    selected_metrics = load_json(artifact_paths["metrics.json"])
    render_single_run_summary_cards(selected_run, selected_metrics)
    render_single_run_report(
        selected_run,
        selected_config,
        selected_metrics,
        project_root,
    )


def _format_run_selector_label(run_table: pd.DataFrame, run_id: str) -> str:
    """Format a compact label for the single-run selector."""
    matches = run_table[run_table["run_id"].astype(str) == str(run_id)]
    if matches.empty:
        return str(run_id)
    row = matches.iloc[0]
    date_value = row.get("run_datetime")
    if pd.isna(date_value):
        date_label = "unknown date"
    else:
        date_label = pd.Timestamp(date_value).strftime("%Y-%m-%d %H:%M")
    dataset = str(row.get("dataset_id") or "dataset")
    technique = str(row.get("technique_id") or "technique")
    status = str(row.get("run_status") or "status")
    return f"{date_label} | {run_id} | {dataset} | {technique} | {status}"


def _runs_leaderboard_dataframe(runs: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a sortable dataframe from discovered run metadata."""
    leaderboard = pd.DataFrame(runs)
    if "run_datetime" not in leaderboard.columns:
        leaderboard["run_datetime"] = pd.NaT
    leaderboard["run_datetime"] = pd.to_datetime(leaderboard["run_datetime"], errors="coerce")
    if "dataset_mode" not in leaderboard.columns:
        leaderboard["dataset_mode"] = "unknown"
    leaderboard["dataset_mode"] = leaderboard["dataset_mode"].fillna("").replace("", "unknown")
    if "generator" not in leaderboard.columns:
        leaderboard["generator"] = ""
    if "generator_mode" not in leaderboard.columns:
        leaderboard["generator_mode"] = ""
    leaderboard["generator"] = leaderboard["generator"].fillna("")
    leaderboard.loc[leaderboard["generator"] == "", "generator"] = leaderboard["generator_mode"].fillna("")
    return leaderboard


def _numeric_metric_options(leaderboard: pd.DataFrame) -> list[str]:
    """Return numeric run-level metric columns suitable for ranking/comparison."""
    excluded = {
        "run_id",
        "dataset_id",
        "dataset_mode",
        "technique_id",
        "benchmark_id",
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
        "reranker_model",
        "run_datetime",
        "run_status",
        "manifest_status",
        "manifest_missing_field_count",
        "random_seed",
        "git_commit_sha",
        "git_dirty",
        "query_ids_fingerprint",
        "prompt_template_version",
        "full_experiment",
        "artifacts",
    }
    return [
        column
        for column in leaderboard.columns
        if column not in excluded and pd.to_numeric(leaderboard[column], errors="coerce").notna().any()
    ]


def render_leaderboard_page(project_root: Path) -> None:
    """Render previous runs, paper-ready leaderboard exports, plots, and statistics."""
    st.title("Leaderboard")
    st.caption("Filter saved runs, inspect benchmark coverage, export paper tables, and review leaderboard plots.")

    runs = discover_runs(project_root / "runs")
    if not runs:
        st.info("No runs found yet.")
        return

    leaderboard_columns = [
        "run_id",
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
        "reranker_model",
        "run_datetime",
        "run_status",
        "full_experiment",
        "requested_questions",
        "evaluated_questions",
        "available_questions",
        "coverage_pct",
        "sample_size",
        "top_k",
        "chunk_size",
        "overlap",
        "exact_match",
        "token_f1",
        "contains_answer",
        "recall_at_k",
        "hit_at_k",
        "precision_at_k",
        "mrr",
        "ndcg",
        "map",
        "mcq_accuracy",
        "invalid_response_rate",
        "citation_coverage",
        "citation_overlap_score",
        "unsupported_answer_flag",
        "original_context_tokens",
        "compressed_context_tokens",
        "compression_ratio",
        "actual_iterations",
        "number_of_subquestions",
        "unique_chunks_retrieved",
        "duplicate_chunk_count",
        "correction_rate",
        "abstention_rate",
        "evidence_sufficient_initial_rate",
        "evidence_sufficient_final_rate",
        "average_correction_rounds",
        "initial_verification_pass_rate",
        "final_verification_pass_rate",
        "revision_rate",
        "average_initial_verification_score",
        "average_final_verification_score",
        "retrieval_rate",
        "warning_rate",
        "initial_critique_pass_rate",
        "final_critique_pass_rate",
        "average_revision_rounds",
        "average_confidence_score",
        "median_confidence_score",
        "answer_rate",
        "coverage_rate",
        "selective_accuracy",
        "selective_risk",
        "average_graph_expanded_chunks",
        "graph_node_count",
        "graph_edge_count",
        "average_final_context_chunks",
        "average_selected_summary_nodes",
        "average_selected_leaf_chunks",
        "average_final_evidence_count",
        "hierarchy_node_count",
        "hierarchy_levels",
        "average_agent_steps",
        "average_tool_calls",
        "retrieval_tool_call_rate",
        "verification_tool_call_rate",
        "agent_failure_rate",
        "average_unique_evidence_count",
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
        "blocked_chunk_rate",
        "allowed_context_rate",
        "redaction_rate",
        "privacy_warning_rate",
        "privacy_abstention_rate",
        "total_latency_seconds",
        "average_latency_seconds",
    ]
    leaderboard = pd.DataFrame(
        [{column: run.get(column) for column in leaderboard_columns} for run in runs]
    )
    leaderboard["run_datetime"] = pd.to_datetime(leaderboard["run_datetime"], errors="coerce")
    leaderboard["dataset_mode"] = leaderboard["dataset_mode"].fillna("").replace("", "unknown")
    leaderboard["generator"] = leaderboard["generator"].fillna("")
    leaderboard.loc[leaderboard["generator"] == "", "generator"] = leaderboard["generator_mode"].fillna("")

    with st.expander("Filters", expanded=True):
        filter_cols = st.columns(4)
        dataset_filter = filter_cols[0].multiselect(
            "Dataset",
            sorted(str(value) for value in leaderboard["dataset_id"].dropna().unique()),
            key="results_dataset_filter",
        )
        mode_filter = filter_cols[1].multiselect(
            "Dataset mode/profile",
            sorted(str(value) for value in leaderboard["dataset_mode"].dropna().unique()),
            key="results_mode_filter",
        )
        benchmark_filter = filter_cols[2].multiselect(
            "Benchmark",
            sorted(str(value) for value in leaderboard["benchmark_id"].dropna().unique()),
            key="results_benchmark_filter",
        )
        technique_filter = filter_cols[3].multiselect(
            "Technique",
            sorted(str(value) for value in leaderboard["technique_id"].dropna().unique()),
            key="results_technique_filter",
        )
        filter_cols_2 = st.columns(5)
        generator_provider_filter = filter_cols_2[0].multiselect(
            "Generator provider",
            sorted(str(value) for value in leaderboard["generator_provider"].dropna().unique()),
            key="results_generator_provider_filter",
        )
        generator_model_filter = filter_cols_2[1].multiselect(
            "Generator model",
            sorted(str(value) for value in leaderboard["generator_model"].dropna().unique()),
            key="results_generator_model_filter",
        )
        embedding_filter = filter_cols_2[2].multiselect(
            "Embedding model",
            sorted(str(value) for value in leaderboard["embedding_model"].dropna().unique()),
            key="results_embedding_filter",
        )
        status_filter = filter_cols_2[3].multiselect(
            "Run status",
            sorted(str(value) for value in leaderboard["run_status"].dropna().unique()),
            default=[
                status
                for status in ("complete", "completed")
                if status in set(leaderboard["run_status"].dropna().astype(str))
            ],
            key="results_status_filter",
        )
        full_filter = filter_cols_2[4].multiselect(
            "Full experiment",
            sorted(str(value) for value in leaderboard["full_experiment"].dropna().unique()),
            key="results_full_filter",
        )
        filter_cols_3 = st.columns(3)
        valid_dates = leaderboard["run_datetime"].dropna()
        if not valid_dates.empty:
            date_range = filter_cols_3[0].date_input(
                "Date range",
                value=(valid_dates.min().date(), valid_dates.max().date()),
                key="results_date_range",
            )
        else:
            date_range = ()
        benchmark_status_filter = filter_cols_3[1].multiselect(
            "Benchmark computation",
            sorted(str(value) for value in leaderboard["benchmark_status"].dropna().unique()),
            key="results_benchmark_status_filter",
        )
        metric_options = _numeric_metric_options(leaderboard)
        sort_options = ["run_datetime", *metric_options]
        sort_choice = filter_cols_3[2].selectbox(
            "Sort by",
            sort_options,
            index=0,
            format_func=lambda value: "date" if value == "run_datetime" else value,
            key="results_sort",
        )

    filtered = leaderboard.copy()
    for column, selected in (
        ("dataset_id", dataset_filter),
        ("dataset_mode", mode_filter),
        ("benchmark_id", benchmark_filter),
        ("technique_id", technique_filter),
        ("generator_provider", generator_provider_filter),
        ("generator_model", generator_model_filter),
        ("embedding_model", embedding_filter),
        ("run_status", status_filter),
        ("full_experiment", full_filter),
        ("benchmark_status", benchmark_status_filter),
    ):
        if selected:
            filtered = filtered[filtered[column].astype(str).isin(selected)]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        filtered = filtered[
            filtered["run_datetime"].isna()
            | (
                (filtered["run_datetime"].dt.date >= start_date)
                & (filtered["run_datetime"].dt.date <= end_date)
            )
        ]

    ascending = sort_choice in {"average_latency_seconds", "total_latency_seconds", "compression_ratio", "invalid_response_rate", "unsupported_answer_flag"}
    if sort_choice in filtered.columns:
        filtered = filtered.sort_values(by=sort_choice, ascending=ascending, na_position="last")

    paper_table = paper_leaderboard(filtered)
    st.subheader("Paper-ready leaderboard")
    if filtered.empty:
        st.info("No runs match the selected filters.")
        return
    render_results_benchmark_summary(filtered)
    readiness_df = pd.DataFrame(paper_readiness_rows(filtered))
    st.dataframe(
        arrow_safe_dataframe(readiness_df),
        width="stretch",
        hide_index=True,
    )
    st.dataframe(
        arrow_safe_dataframe(paper_table),
        width="stretch",
        hide_index=True,
    )
    st.caption(f"Showing {len(filtered):,} run(s). Use the Comparison page to select runs for statistical comparison.")

    with st.expander("Methods metadata and metric validity", expanded=False):
        methods_table = reproducibility_table(filtered)
        if not methods_table.empty:
            st.markdown("**Reproducibility metadata**")
            st.dataframe(arrow_safe_dataframe(methods_table), width="stretch", hide_index=True)
            method_cols = st.columns(3)
            method_cols[0].download_button(
                "Download metadata CSV",
                data=dataframe_to_csv_bytes(methods_table),
                file_name="reproducibility_metadata.csv",
                mime="text/csv",
                key="download_reproducibility_metadata_csv",
            )
            method_cols[1].download_button(
                "Download metadata LaTeX",
                data=dataframe_to_latex_bytes(methods_table),
                file_name="reproducibility_metadata.tex",
                mime="text/x-tex",
                key="download_reproducibility_metadata_latex",
            )
            method_cols[2].download_button(
                "Download metadata Markdown",
                data=dataframe_to_markdown_bytes(methods_table),
                file_name="reproducibility_metadata.md",
                mime="text/markdown",
                key="download_reproducibility_metadata_markdown",
            )
        validity_table = metric_validity_table(filtered)
        if not validity_table.empty:
            st.markdown("**Metric validity notes**")
            st.dataframe(arrow_safe_dataframe(validity_table), width="stretch", hide_index=True)
            st.download_button(
                "Download metric validity Markdown",
                data=dataframe_to_markdown_bytes(validity_table),
                file_name="metric_validity_notes.md",
                mime="text/markdown",
                key="download_metric_validity_markdown",
            )

    render_incomplete_run_delete_controls(
        project_root,
        filtered,
    )

    export_cols = st.columns(5)
    export_cols[0].download_button(
        "Download leaderboard CSV",
        data=dataframe_to_csv_bytes(paper_table),
        file_name="leaderboard.csv",
        mime="text/csv",
        key="download_leaderboard_csv",
    )
    export_cols[1].download_button(
        "Download leaderboard Excel",
        data=dataframe_to_excel_bytes(paper_table),
        file_name="leaderboard.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="download_leaderboard_excel",
    )
    export_cols[2].download_button(
        "Download LaTeX table",
        data=dataframe_to_latex_bytes(paper_table),
        file_name="leaderboard.tex",
        mime="text/x-tex",
        key="download_leaderboard_latex",
    )
    export_cols[3].download_button(
        "Download Markdown table",
        data=dataframe_to_markdown_bytes(paper_table),
        file_name="leaderboard.md",
        mime="text/markdown",
        key="download_leaderboard_markdown",
    )

    plot_option_cols = st.columns([1, 1])
    paper_plot_style = plot_option_cols[0].radio(
        "Paper plot style",
        ("grayscale", "color"),
        horizontal=True,
        key="paper_plot_style",
        help="Grayscale is the default for print-friendly publication figures.",
    )
    paper_top_n = plot_option_cols[1].number_input(
        "Top N techniques in plots",
        min_value=0,
        value=0,
        step=1,
        key="paper_top_n_techniques",
        help="Use 0 to include every technique.",
    )

    if st.button("Generate Paper Export", type="primary", key="generate_paper_export"):
        export_info = create_paper_export(
            runs=runs,
            leaderboard=paper_table,
            project_root=project_root,
            selected_run_ids=[],
            comparison_metric=choose_quality_metric(paper_table) or "token_f1",
            plot_style=paper_plot_style,
            top_n_techniques=int(paper_top_n) or None,
        )
        st.session_state["paper_export_info"] = {
            "export_dir": str(export_info["export_dir"]),
            "zip_path": str(export_info["zip_path"]),
        }
        st.success(f"Paper export created: {export_info['export_dir']}")

    export_info = st.session_state.get("paper_export_info")
    if isinstance(export_info, dict) and export_info.get("zip_path"):
        zip_path = Path(str(export_info["zip_path"]))
        export_cols[4].download_button(
            "Download paper-ready results zip",
            data=zip_path.read_bytes() if zip_path.exists() else b"",
            file_name=zip_path.name,
            mime="application/zip",
            disabled=not zip_path.exists(),
            key="download_paper_results_zip",
        )
        if export_info.get("export_dir"):
            st.caption(f"Latest paper export folder: `{export_info['export_dir']}`")

    st.subheader("Leaderboard Plots")
    render_results_plots(filtered)


def render_comparison_page(project_root: Path) -> None:
    """Render dedicated multi-run comparison workflows."""
    st.title("Comparison")
    st.caption("Select two or more saved runs, compare all benchmark metrics, and export paper-ready comparison tables.")

    runs = discover_runs(project_root / "runs")
    if not runs:
        st.info("No runs found yet.")
        return

    leaderboard = _runs_leaderboard_dataframe(runs)
    with st.expander("Filters", expanded=True):
        filter_cols = st.columns(4)
        dataset_filter = filter_cols[0].multiselect(
            "Dataset",
            sorted(str(value) for value in leaderboard.get("dataset_id", pd.Series(dtype=object)).dropna().unique()),
            key="comparison_dataset_filter",
        )
        benchmark_filter = filter_cols[1].multiselect(
            "Benchmark",
            sorted(str(value) for value in leaderboard.get("benchmark_id", pd.Series(dtype=object)).dropna().unique()),
            key="comparison_benchmark_filter",
        )
        technique_filter = filter_cols[2].multiselect(
            "Technique",
            sorted(str(value) for value in leaderboard.get("technique_id", pd.Series(dtype=object)).dropna().unique()),
            key="comparison_technique_filter",
        )
        status_filter = filter_cols[3].multiselect(
            "Run status",
            sorted(str(value) for value in leaderboard.get("run_status", pd.Series(dtype=object)).dropna().unique()),
            default=[
                status
                for status in ("complete", "completed")
                if status in set(leaderboard.get("run_status", pd.Series(dtype=object)).dropna().astype(str))
            ],
            key="comparison_status_filter",
        )

    filtered = leaderboard.copy()
    for column, selected in (
        ("dataset_id", dataset_filter),
        ("benchmark_id", benchmark_filter),
        ("technique_id", technique_filter),
        ("run_status", status_filter),
    ):
        if selected and column in filtered.columns:
            filtered = filtered[filtered[column].astype(str).isin(selected)]
    if "run_datetime" in filtered.columns:
        filtered = filtered.sort_values("run_datetime", ascending=False, na_position="last")

    if filtered.empty:
        st.info("No runs match the selected filters.")
        return

    batch_groups = comparison_batch_groups(filtered)
    if batch_groups:
        batch_cols = st.columns([3, 1])
        batch_labels = [group["label"] for group in batch_groups]
        selected_batch_label = batch_cols[0].selectbox(
            "Batch comparison",
            batch_labels,
            key="comparison_batch_selector",
            help=(
                "Select a batch created by Run uploaded simulations. Older manually "
                "selected runs are not grouped automatically."
            ),
        )
        selected_batch = next(
            group for group in batch_groups if group["label"] == selected_batch_label
        )
        if batch_cols[1].button(
            "Select batch",
            type="secondary",
            key="comparison_select_batch_runs",
        ):
            st.session_state["comparison_selected_run_ids"] = selected_batch["run_ids"]
            st.session_state.pop("latest_multi_run_comparison", None)
        st.caption(
            f"Batch contains {len(selected_batch['run_ids']):,} run(s): "
            + ", ".join(selected_batch["run_ids"][:5])
            + (" ..." if len(selected_batch["run_ids"]) > 5 else "")
        )

    paper_table = paper_leaderboard(filtered)
    filtered_run_ids = [str(run_id) for run_id in filtered["run_id"].tolist()]
    comparison_seed = [
        str(run_id)
        for run_id in st.session_state.get("comparison_selected_run_ids", [])
        if str(run_id) in filtered_run_ids
    ]
    selectable_table = paper_table.copy()
    selectable_table.insert(
        0,
        "compare",
        selectable_table["run_id"].astype(str).isin(comparison_seed),
    )
    st.subheader("Select runs")
    edited_table = st.data_editor(
        arrow_safe_dataframe(selectable_table),
        width="stretch",
        hide_index=True,
        disabled=[column for column in selectable_table.columns if column != "compare"],
        column_config={
            "compare": st.column_config.CheckboxColumn(
                "compare",
                help="Select runs for paper-ready comparison.",
            )
        },
        key="comparison_run_selector",
    )
    selected_run_ids = [
        str(row["run_id"])
        for row in edited_table.to_dict("records")
        if bool(row.get("compare"))
    ]
    selected_run_ids = [run_id for run_id in selected_run_ids if run_id in filtered_run_ids]
    st.session_state["comparison_selected_run_ids"] = selected_run_ids
    st.caption(f"Showing {len(filtered):,} run(s). Selected {len(selected_run_ids):,} for comparison.")
    if selected_run_ids:
        selected_filtered = filtered[filtered["run_id"].astype(str).isin(selected_run_ids)]
        st.markdown("**Selected-run paper readiness**")
        st.dataframe(
            arrow_safe_dataframe(pd.DataFrame(paper_readiness_rows(selected_filtered))),
            width="stretch",
            hide_index=True,
        )

    selected_filtered = filtered[filtered["run_id"].astype(str).isin(selected_run_ids)] if selected_run_ids else filtered.iloc[0:0]
    primary_metric = primary_comparison_metric(selected_filtered if not selected_filtered.empty else filtered)
    comparison_cols = st.columns([1, 1, 1])
    bootstrap_seed = int(
        comparison_cols[2].number_input(
            "Bootstrap seed",
            min_value=0,
            max_value=2_147_483_647,
            value=int(st.session_state.get("comparison_bootstrap_seed", DEFAULT_BOOTSTRAP_SEED)),
            step=1,
            key="comparison_bootstrap_seed",
        )
    )
    compare_disabled = len(selected_run_ids) < 2
    if comparison_cols[0].button(
        "Compare selected runs",
        type="primary",
        disabled=compare_disabled,
        key="comparison_compare_selected_runs",
    ):
        comparison_summary = multi_run_comparison_summary(
            runs,
            selected_run_ids,
            primary_metric,
            bootstrap_seed=bootstrap_seed,
        )
        comparison_summary["all_metric_pairwise"] = all_metric_pairwise_rows(
            runs,
            selected_run_ids,
            comparison_summary,
            bootstrap_seed=bootstrap_seed,
        )
        st.session_state["latest_multi_run_comparison"] = comparison_summary
    comparison_cols[1].download_button(
        "Download selected artifacts",
        data=create_artifact_zip(runs, selected_run_ids),
        file_name="selected_run_artifacts.zip",
        mime="application/zip",
        disabled=not selected_run_ids,
        key="comparison_selected_artifacts_zip",
    )
    export_compare_cols = st.columns([1, 1])
    if export_compare_cols[0].button(
        "Generate comparison paper export",
        type="secondary",
        disabled=compare_disabled,
        key="generate_comparison_paper_export",
    ):
        export_info = create_paper_export(
            runs=runs,
            leaderboard=paper_table,
            project_root=project_root,
            selected_run_ids=selected_run_ids,
            comparison_metric=primary_metric,
            bootstrap_seed=bootstrap_seed,
            plot_style="grayscale",
            top_n_techniques=None,
        )
        st.session_state["comparison_paper_export_info"] = {
            "export_dir": str(export_info["export_dir"]),
            "zip_path": str(export_info["zip_path"]),
        }
        st.success(f"Comparison export created: {export_info['export_dir']}")
    comparison_export_info = st.session_state.get("comparison_paper_export_info")
    if isinstance(comparison_export_info, dict) and comparison_export_info.get("zip_path"):
        zip_path = Path(str(comparison_export_info["zip_path"]))
        export_compare_cols[1].download_button(
            "Download comparison export zip",
            data=zip_path.read_bytes() if zip_path.exists() else b"",
            file_name=zip_path.name,
            mime="application/zip",
            disabled=not zip_path.exists(),
            key="download_comparison_paper_export_zip",
        )
        if comparison_export_info.get("export_dir"):
            st.caption(f"Latest comparison export folder: `{comparison_export_info['export_dir']}`")

    if compare_disabled:
        st.info("Select at least two runs to enable comparison.")
        return

    comparison = st.session_state.get("latest_multi_run_comparison")
    if isinstance(comparison, dict):
        comparison_ids = [str(run_id) for run_id in comparison.get("selected_run_ids", [])]
        if comparison_ids == selected_run_ids:
            render_multi_run_comparison(comparison)
        else:
            st.info("Selection changed. Click Compare selected runs to refresh the paper-ready comparison.")
    else:
        st.info("Click Compare selected runs to generate paper-ready comparison outputs for all benchmark metrics.")


def render_single_run_summary_cards(run: dict[str, Any], metrics_payload: dict[str, Any]) -> None:
    """Render compact paper-facing summary cards for one run."""
    metrics = metrics_payload.get("metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    main_score = (
        run.get("token_f1")
        or metrics.get("token_f1")
        or run.get("exact_match")
        or metrics.get("exact_match")
        or run.get("mcq_accuracy")
        or metrics.get("mcq_accuracy")
    )
    latency = run.get("average_latency_seconds")
    latency_payload = metrics_payload.get("latency", {})
    if latency in (None, "") and isinstance(latency_payload, dict):
        latency = latency_payload.get("average_seconds")

    cols = st.columns(6)
    cols[0].metric("Dataset", str(run.get("dataset_id") or "unknown"))
    cols[1].metric("Technique", str(run.get("technique_id") or "unknown"))
    cols[2].metric("Status", str(run.get("run_status") or "unknown"))
    cols[3].metric("Evaluated N", format_metric_value(run.get("evaluated_questions")))
    cols[4].metric("Main score", format_metric_value(main_score))
    cols[5].metric("Avg latency", format_metric_value(latency))


def comparison_batch_groups(leaderboard: pd.DataFrame) -> list[dict[str, Any]]:
    """Return explicit uploaded simulation batches for comparison selection."""
    if leaderboard.empty or "run_id" not in leaderboard.columns:
        return []

    groups: list[dict[str, Any]] = []
    if "simulation_batch_id" in leaderboard.columns:
        explicit = leaderboard[
            leaderboard["simulation_batch_id"].fillna("").astype(str).str.strip() != ""
        ]
        for batch_id, group in explicit.groupby(explicit["simulation_batch_id"].astype(str)):
            run_ids = group_run_ids_by_time(group)
            if len(run_ids) < 2:
                continue
            batch_name = str(group.get("simulation_batch_name", pd.Series(dtype=object)).dropna().astype(str).iloc[0]) if "simulation_batch_name" in group.columns and not group["simulation_batch_name"].dropna().empty else batch_id
            groups.append(
                {
                    "kind": "explicit",
                    "label": f"{batch_name} ({len(run_ids)} runs)",
                    "run_ids": run_ids,
                }
            )

    seen: set[tuple[str, ...]] = set()
    unique_groups = []
    for group in groups:
        key = tuple(group["run_ids"])
        if key in seen:
            continue
        seen.add(key)
        unique_groups.append(group)
    return unique_groups


def group_run_ids_by_time(group: pd.DataFrame) -> list[str]:
    """Return run ids sorted by run time ascending when available."""
    sortable = group.copy()
    if "run_datetime" in sortable.columns:
        sortable["run_datetime"] = pd.to_datetime(sortable["run_datetime"], errors="coerce")
        sortable = sortable.sort_values("run_datetime", ascending=True, na_position="last")
    return [str(run_id) for run_id in sortable["run_id"].tolist()]


def primary_comparison_metric(leaderboard: pd.DataFrame) -> str:
    """Choose a stable primary metric without asking the user to select one."""
    metric_options = _numeric_metric_options(leaderboard)
    for metric in (
        "mcq_accuracy",
        "token_f1",
        "exact_match",
        "contains_answer",
        "recall_at_k",
        "ndcg",
        "average_latency_seconds",
    ):
        if metric in metric_options:
            return metric
    preferred = choose_quality_metric(leaderboard)
    if preferred in metric_options:
        return str(preferred)
    return metric_options[0] if metric_options else "token_f1"


def all_metric_pairwise_rows(
    runs: list[dict[str, Any]],
    selected_run_ids: list[str],
    base_summary: dict[str, Any],
    *,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    """Compute pairwise comparison rows for every available benchmark metric."""
    return all_metric_pairwise_rows_for_export(
        runs,
        selected_run_ids,
        base_summary,
        bootstrap_seed=bootstrap_seed,
    )


def render_single_run_report(
    run: dict[str, Any],
    config: dict[str, Any],
    metrics_payload: dict[str, Any],
    project_root: Path,
) -> None:
    """Render a complete single-run report from raw run artifacts."""
    run_id = str(run.get("run_id", "run"))
    artifacts = run.get("artifacts") or {}
    metadata = single_run_metadata(run, config, metrics_payload)
    metadata_df = pd.DataFrame(
        [{"Field": label, "Value": format_metric_value(metadata.get(key, ""))} for key, label in (
            ("run_id", "run_id"),
            ("dataset_id", "dataset"),
            ("dataset_mode", "dataset mode/profile"),
            ("technique_id", "technique"),
            ("benchmark_id", "benchmark(s)"),
            ("benchmark_status", "benchmark status"),
            ("computed_benchmarks", "computed benchmarks"),
            ("benchmark_metrics", "benchmark metrics"),
            ("generator", "generator"),
            ("embedding_model", "embedding model"),
            ("reranker_model", "reranker"),
            ("run_status", "run status"),
            ("full_experiment", "full experiment"),
            ("requested_questions", "requested questions"),
            ("evaluated_questions", "evaluated questions"),
            ("available_questions", "available questions"),
            ("coverage_pct", "coverage %"),
            ("chunk_size", "chunk size"),
            ("overlap", "overlap"),
            ("top_k", "top_k"),
            ("random_seed", "random seed"),
            ("prompt_template_version", "prompt/template version"),
            ("manifest_status", "run manifest status"),
            ("run_datetime", "run date/time"),
        )]
    )
    st.dataframe(arrow_safe_dataframe(metadata_df), width="stretch", hide_index=True)

    download_cols = st.columns(6)
    artifact_names = (
        "metrics.json",
        "config.yaml",
        "predictions.jsonl",
        "retrieved_contexts.jsonl",
        "rag_card.md",
        "run_manifest.json",
    )
    for index, artifact_name in enumerate(artifact_names):
        with download_cols[index % len(download_cols)]:
            path = artifacts.get(artifact_name)
            render_artifact_download(path, artifact_name, run_id) if isinstance(path, Path) else st.button(artifact_name, disabled=True)

    report_md = single_run_report_markdown(run, config, metrics_payload)
    report_tex = single_run_report_latex(run, config, metrics_payload)
    report_cols = st.columns(4)
    report_cols[0].download_button(
        "Download single-run report Markdown",
        data=report_md,
        file_name=f"{run_id}_single_run_report.md",
        mime="text/markdown",
        key=f"download_{run_id}_single_report_md",
    )
    report_cols[1].download_button(
        "Download single-run report LaTeX",
        data=report_tex,
        file_name=f"{run_id}_single_run_report.tex",
        mime="text/x-tex",
        key=f"download_{run_id}_single_report_tex",
    )
    report_cols[2].download_button(
        "Download single-run report zip",
        data=single_run_report_zip_bytes(run, config, metrics_payload),
        file_name=f"{run_id}_single_run_report.zip",
        mime="application/zip",
        key=f"download_{run_id}_single_report_zip",
    )
    if report_cols[3].button("Create single-run export folder", key=f"create_single_export_{run_id}"):
        export_info = create_single_run_export(
            run=run,
            config=config,
            metrics_payload=metrics_payload,
            project_root=project_root,
        )
        st.session_state["single_run_export_info"] = {
            "export_dir": str(export_info["export_dir"]),
            "zip_path": str(export_info["zip_path"]),
        }
        st.success(f"Single-run export created: {export_info['export_dir']}")

    single_export = st.session_state.get("single_run_export_info")
    if isinstance(single_export, dict) and single_export.get("export_dir"):
        st.caption(f"Latest single-run export folder: `{single_export['export_dir']}`")

    with st.expander("Run configuration", expanded=False):
        st.json(config or {})

    with st.expander("Run manifest", expanded=False):
        manifest_path = artifacts.get("run_manifest.json")
        manifest_payload = load_json(manifest_path) if isinstance(manifest_path, Path) else {}
        if manifest_payload:
            warnings = manifest_payload.get("warnings", [])
            if isinstance(warnings, list) and warnings:
                st.warning("Manifest has missing reproducibility fields: " + ", ".join(str(item) for item in warnings[:12]))
            st.json(manifest_payload)
        else:
            st.warning("This is a legacy run without run_manifest.json.")

    with st.expander("Aggregate metrics", expanded=True):
        grouped = grouped_single_run_metrics(metrics_payload)
        if not grouped:
            st.info("No aggregate metrics available in metrics.json.")
        for group_name, rows in grouped.items():
            st.markdown(f"**{group_name}**")
            st.dataframe(
                arrow_safe_dataframe(
                    pd.DataFrame(
                        [
                            {"Metric": row["metric"], "Value": format_metric_value(row["value"])}
                            for row in rows
                        ]
                    )
                ),
                width="stretch",
                hide_index=True,
            )

    with st.expander("Benchmark routing results", expanded=True):
        rows = benchmark_result_rows(metrics_payload)
        if rows:
            st.dataframe(arrow_safe_dataframe(pd.DataFrame(rows)), width="stretch", hide_index=True)
        else:
            st.info("No benchmark routing results available.")

    with st.expander("Per-query metrics", expanded=False):
        per_query = metrics_payload.get("per_query", [])
        if isinstance(per_query, list) and per_query:
            st.dataframe(arrow_safe_dataframe(pd.DataFrame(per_query)), width="stretch", hide_index=True)
        else:
            st.info("No per-query metrics available.")

    with st.expander("Predictions preview", expanded=False):
        predictions_path = artifacts.get("predictions.jsonl")
        predictions = load_jsonl(predictions_path, limit=20) if isinstance(predictions_path, Path) else []
        if predictions:
            st.dataframe(arrow_safe_dataframe(pd.DataFrame(predictions)), width="stretch", hide_index=True)
        else:
            st.info("No predictions found for this run.")

    with st.expander("Retrieved contexts preview", expanded=False):
        contexts_path = artifacts.get("retrieved_contexts.jsonl")
        contexts = load_jsonl(contexts_path, limit=20) if isinstance(contexts_path, Path) else []
        if contexts:
            st.dataframe(arrow_safe_dataframe(pd.DataFrame(contexts)), width="stretch", hide_index=True)
        else:
            st.info("No retrieved contexts found for this run.")

    with st.expander("RAG Card preview", expanded=False):
        rag_card_path = artifacts.get("rag_card.md")
        if isinstance(rag_card_path, Path) and rag_card_path.exists():
            st.markdown(rag_card_path.read_text(encoding="utf-8"))
        else:
            st.info("No RAG Card found for this run.")


def render_statistical_comparison(summary: dict[str, Any]) -> None:
    """Render statistical comparison results as a readable report."""
    status = str(summary.get("status") or "")
    metric = str(summary.get("metric") or "")
    if status != "computed":
        st.warning(str(summary.get("reason") or "Comparison is unavailable."))
        with st.expander("Raw comparison payload", expanded=False):
            st.json(summary)
        return

    run_a = str(summary.get("run_a") or "")
    run_b = str(summary.get("run_b") or "")
    paired_count = int(summary.get("paired_count") or 0)
    mean_difference = float(summary.get("mean_difference") or 0.0)
    ci = summary.get("bootstrap_ci_95")
    wilcoxon = summary.get("wilcoxon")

    st.markdown(f"**Metric:** `{metric}`")
    st.markdown(f"**Comparison:** `{run_a}` minus `{run_b}`")
    if mean_difference > 0:
        st.success(f"`{run_a}` is higher on average by {format_metric_value(mean_difference)}.")
    elif mean_difference < 0:
        st.error(f"`{run_b}` is higher on average by {format_metric_value(abs(mean_difference))}.")
    else:
        st.info("The paired mean difference is zero.")

    metric_cols = st.columns(5)
    metric_cols[0].metric("Paired queries", f"{paired_count:,}")
    metric_cols[1].metric(f"{run_a} wins", str(summary.get("win_count", 0)))
    metric_cols[2].metric(f"{run_b} wins", str(summary.get("loss_count", 0)))
    metric_cols[3].metric("Ties", str(summary.get("tie_count", 0)))
    metric_cols[4].metric("Mean diff", format_metric_value(mean_difference))

    rows = [
        {"Field": "Metric", "Value": metric},
        {"Field": "Run A", "Value": run_a},
        {"Field": "Run B", "Value": run_b},
        {"Field": "Paired query count", "Value": paired_count},
        {"Field": "Mean difference (A - B)", "Value": format_metric_value(mean_difference)},
    ]
    if isinstance(ci, dict):
        rows.append(
            {
                "Field": "Bootstrap 95% CI",
                "Value": f"{format_metric_value(ci.get('low'))} to {format_metric_value(ci.get('high'))}",
            }
        )
    if isinstance(wilcoxon, dict):
        rows.append({"Field": "Wilcoxon available", "Value": str(bool(wilcoxon.get("available")))})
        if wilcoxon.get("available"):
            rows.extend(
                [
                    {"Field": "Wilcoxon statistic", "Value": format_metric_value(wilcoxon.get("statistic"))},
                    {"Field": "Wilcoxon p-value", "Value": format_metric_value(wilcoxon.get("pvalue"))},
                ]
            )
    st.dataframe(arrow_safe_dataframe(pd.DataFrame(rows)), width="stretch", hide_index=True)
    st.caption("Positive mean difference means Run A scored higher than Run B on paired queries.")
    with st.expander("Raw comparison payload", expanded=False):
        st.json(summary)


def render_multi_run_comparison(summary: dict[str, Any]) -> None:
    """Render multi-run comparison as paper-ready tables and figures."""
    if str(summary.get("status") or "") != "computed":
        st.warning(str(summary.get("reason") or "Comparison is unavailable."))
        with st.expander("Raw comparison payload", expanded=False):
            st.json(summary)
        return

    metric = str(summary.get("metric") or "")
    ranking = pd.DataFrame(summary.get("ranking", []))
    pairwise = pd.DataFrame(summary.get("all_metric_pairwise") or summary.get("pairwise", []))
    benchmark_matrix = pd.DataFrame(summary.get("benchmark_metric_matrix", []))
    metric_rankings = pd.DataFrame(summary.get("metric_rankings", []))
    if ranking.empty:
        st.warning("No ranking rows were produced.")
        return

    best_run = str(summary.get("best_run_id") or ranking.iloc[0].get("run_id", ""))
    direction = "higher is better" if summary.get("higher_is_better", True) else "lower is better"
    st.success(f"Primary paper ranking uses `{metric}`: best selected run is `{best_run}` ({direction}).")
    warnings = [str(item) for item in summary.get("warnings", []) if item]
    if warnings:
        st.warning(
            "Exploratory comparison: "
            + " ".join(warnings[:4])
            + (" Additional warnings are included in the raw comparison payload." if len(warnings) > 4 else "")
        )

    ranking_display = comparison_ranking_table(ranking, metric)
    benchmark_display = comparison_benchmark_table(benchmark_matrix)
    winner_display = comparison_winner_table(metric_rankings)
    pairwise_display = comparison_pairwise_table(pairwise)
    metric_columns = comparison_numeric_metric_columns(benchmark_display)

    overview_cols = st.columns(4)
    overview_cols[0].metric("Selected runs", str(len(ranking)))
    overview_cols[1].metric("Benchmark metrics", str(len(metric_columns)))
    overview_cols[2].metric("Pairwise rows", str(len(pairwise_display)))
    overview_cols[3].metric("Primary metric", metric)

    st.markdown("**Paper Figure 1. Primary ranking**")
    render_comparison_ranking_chart(ranking_display, metric)

    figure_cols = st.columns(2)
    with figure_cols[0]:
        st.markdown("**Paper Figure 2. Metric winner counts**")
        render_comparison_winner_count_chart(winner_display)
    with figure_cols[1]:
        st.markdown("**Paper Figure 3. Latency vs primary metric**")
        render_comparison_latency_chart(benchmark_display, metric)

    st.markdown("**Paper Figure Set 4. All benchmark metrics by run**")
    render_all_metric_comparison_charts(benchmark_display)

    st.markdown("**Paper Figure 5. Compact benchmark metric profile**")
    render_comparison_metric_profile_chart(benchmark_display, metric)

    pairwise_fig_cols = st.columns(2)
    with pairwise_fig_cols[0]:
        st.markdown("**Paper Figure 6. Pairwise mean differences**")
        render_pairwise_difference_chart(pairwise_display)
    with pairwise_fig_cols[1]:
        st.markdown("**Paper Figure 7. Pairwise p-values**")
        render_pairwise_pvalue_chart(pairwise_display)

    st.markdown("**Paper Table 1. Benchmark metrics by run**")
    if benchmark_display.empty:
        st.info("No benchmark-wide metric matrix was produced.")
    else:
        st.dataframe(arrow_safe_dataframe(benchmark_display), width="stretch", hide_index=True)

    st.markdown("**Paper Table 2. Best run per benchmark metric**")
    if winner_display.empty:
        st.info("No metric winner table was produced.")
    else:
        st.dataframe(arrow_safe_dataframe(winner_display), width="stretch", hide_index=True)

    st.markdown("**Paper Table 3. Multi-run primary ranking**")
    st.dataframe(arrow_safe_dataframe(ranking_display), width="stretch", hide_index=True)

    st.markdown("**Paper Table 4. Pairwise statistical comparison across all metrics**")
    if pairwise_display.empty:
        st.info("No pairwise rows were produced.")
    else:
        st.dataframe(arrow_safe_dataframe(pairwise_display), width="stretch", hide_index=True)

    with st.expander("Download comparison tables and raw details", expanded=False):
        render_multi_run_comparison_downloads(
            ranking_display=ranking_display,
            benchmark_matrix=benchmark_display,
            metric_rankings=winner_display,
            pairwise=pairwise_display,
        )

    with st.expander("Raw comparison payload", expanded=False):
        st.json(summary)


def render_comparison_winner_count_chart(winner_display: pd.DataFrame) -> None:
    """Render how often each run is best across benchmark metrics."""
    if winner_display.empty or "best_run" not in winner_display.columns:
        st.info("No winner data is available.")
        return
    chart = winner_display["best_run"].fillna("").astype(str).value_counts().reset_index()
    chart.columns = ["run", "metric_wins"]
    chart = chart[chart["run"].astype(str).str.strip() != ""]
    if chart.empty:
        st.info("No winner data is available.")
        return
    st.bar_chart(chart, x="run", y="metric_wins")


def render_all_metric_comparison_charts(benchmark_display: pd.DataFrame) -> None:
    """Render one paper-style bar chart for each available benchmark metric."""
    if benchmark_display.empty:
        st.info("No benchmark metrics are available for plotting.")
        return
    metric_columns = comparison_numeric_metric_columns(benchmark_display)
    if not metric_columns:
        st.info("No numeric benchmark metrics are available for plotting.")
        return
    for index in range(0, len(metric_columns), 2):
        cols = st.columns(2)
        for col, metric_name in zip(cols, metric_columns[index:index + 2]):
            with col:
                chart = benchmark_display[["label", metric_name]].copy()
                chart[metric_name] = pd.to_numeric(chart[metric_name], errors="coerce")
                chart = chart.dropna(subset=[metric_name])
                st.caption(metric_name)
                if chart.empty:
                    st.info("No values.")
                else:
                    st.bar_chart(chart, x="label", y=metric_name)


def render_pairwise_difference_chart(pairwise_display: pd.DataFrame) -> None:
    """Render pairwise mean differences across all computed metrics."""
    difference_column = "mean_difference_a_minus_b"
    if pairwise_display.empty or difference_column not in pairwise_display.columns:
        st.info("No pairwise differences are available.")
        return
    chart = pairwise_display.copy()
    run_a = chart["run_a"].fillna("").astype(str) if "run_a" in chart.columns else pd.Series([""] * len(chart))
    run_b = chart["run_b"].fillna("").astype(str) if "run_b" in chart.columns else pd.Series([""] * len(chart))
    chart["comparison"] = run_a + " vs " + run_b
    chart[difference_column] = pd.to_numeric(chart[difference_column], errors="coerce")
    chart = chart.dropna(subset=[difference_column])
    if chart.empty:
        st.info("No pairwise differences are available.")
        return
    chart = chart[[column for column in ("metric", "comparison", difference_column) if column in chart.columns]]
    st.bar_chart(chart, x="comparison", y=difference_column, color="metric" if "metric" in chart.columns else None)


def render_pairwise_pvalue_chart(pairwise_display: pd.DataFrame) -> None:
    """Render pairwise p-values when Wilcoxon statistics are available."""
    pvalue_column = "holm_p" if "holm_p" in pairwise_display.columns else "wilcoxon_p"
    if pairwise_display.empty or pvalue_column not in pairwise_display.columns:
        st.info("No p-values are available.")
        return
    chart = pairwise_display.copy()
    run_a = chart["run_a"].fillna("").astype(str) if "run_a" in chart.columns else pd.Series([""] * len(chart))
    run_b = chart["run_b"].fillna("").astype(str) if "run_b" in chart.columns else pd.Series([""] * len(chart))
    chart["comparison"] = run_a + " vs " + run_b
    chart[pvalue_column] = pd.to_numeric(chart[pvalue_column], errors="coerce")
    chart = chart.dropna(subset=[pvalue_column])
    if chart.empty:
        st.info("No numeric p-values are available.")
        return
    chart = chart[[column for column in ("metric", "comparison", pvalue_column) if column in chart.columns]]
    st.bar_chart(chart, x="comparison", y=pvalue_column, color="metric" if "metric" in chart.columns else None)


def comparison_run_label(frame: pd.DataFrame) -> pd.Series:
    """Return stable labels that remain readable in paper tables and charts."""
    technique = frame.get("technique", pd.Series([""] * len(frame), index=frame.index)).fillna("").astype(str)
    run_id = frame.get("run_id", pd.Series([""] * len(frame), index=frame.index)).fillna("").astype(str)
    short_id = run_id.str.replace("run_", "", regex=False).str[-13:]
    labels = technique.where(technique.str.strip() != "", run_id)
    duplicated = labels.duplicated(keep=False)
    labels = labels.where(~duplicated, labels + " (" + short_id + ")")
    return labels


def comparison_ranking_table(ranking: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Return a compact paper-facing selected-metric ranking table."""
    display = ranking.copy()
    display["label"] = comparison_run_label(display)
    if "metric_mean" in display.columns:
        display["metric_mean"] = pd.to_numeric(display["metric_mean"], errors="coerce").round(6)
    columns = [
        "rank",
        "label",
        "run_id",
        "dataset",
        "mode",
        "technique",
        "benchmarks_checked",
        "benchmark_status",
        "full",
        "requested_n",
        "evaluated_n",
        "metric_mean",
        "paired_values_n",
    ]
    display = display[[column for column in columns if column in display.columns]]
    if "metric_mean" in display.columns:
        display = display.rename(columns={"metric_mean": metric})
    return display


def comparison_benchmark_table(benchmark_matrix: pd.DataFrame) -> pd.DataFrame:
    """Return a benchmark matrix with concise labels and rounded metric values."""
    if benchmark_matrix.empty:
        return benchmark_matrix
    display = benchmark_matrix.copy()
    display["label"] = comparison_run_label(display)
    metric_columns = comparison_numeric_metric_columns(display)
    for column in metric_columns:
        display[column] = pd.to_numeric(display[column], errors="coerce").round(6)
    front = [
        "label",
        "run_id",
        "dataset",
        "mode",
        "technique",
        "benchmarks_checked",
        "benchmark_status",
        "status",
        "full",
        "evaluated_n",
    ]
    return display[[column for column in [*front, *metric_columns] if column in display.columns]]


def comparison_winner_table(metric_rankings: pd.DataFrame) -> pd.DataFrame:
    """Return a readable best-run table for all available benchmark metrics."""
    if metric_rankings.empty:
        return metric_rankings
    display = metric_rankings.copy()
    if "best_value" in display.columns:
        display["best_value"] = pd.to_numeric(display["best_value"], errors="coerce").round(6)
    return display[
        [column for column in ("metric", "direction", "best_run", "best_value", "runs_with_metric") if column in display.columns]
    ]


def comparison_pairwise_table(pairwise: pd.DataFrame) -> pd.DataFrame:
    """Return all pairwise rows for two or more selected runs."""
    if pairwise.empty:
        return pairwise
    display = pairwise.copy()
    for column in ("mean_difference_a_minus_b", "raw_mean_difference_a_minus_b", "effect_size_cohens_dz", "wilcoxon_p", "holm_p"):
        if column in display.columns:
            display[column] = pd.to_numeric(display[column], errors="coerce").round(6)
    return display


def comparison_numeric_metric_columns(frame: pd.DataFrame) -> list[str]:
    """Return metric columns from a comparison dataframe."""
    metadata_columns = {
        "label",
        "run_id",
        "dataset",
        "mode",
        "technique",
        "benchmarks_checked",
        "benchmark_status",
        "status",
        "full",
        "evaluated_n",
        "rank",
        "requested_n",
        "paired_values_n",
    }
    return [
        column
        for column in frame.columns
        if column not in metadata_columns and pd.to_numeric(frame[column], errors="coerce").notna().any()
    ]


def render_comparison_ranking_chart(ranking_display: pd.DataFrame, metric: str) -> None:
    """Render the main selected-metric bar chart."""
    if ranking_display.empty or metric not in ranking_display.columns:
        st.info("No selected metric values are available for plotting.")
        return
    chart = ranking_display[["label", metric]].copy()
    chart[metric] = pd.to_numeric(chart[metric], errors="coerce")
    chart = chart.dropna(subset=[metric])
    if chart.empty:
        st.info("No selected metric values are available for plotting.")
        return
    st.bar_chart(chart, x="label", y=metric)


def render_comparison_latency_chart(benchmark_display: pd.DataFrame, metric: str) -> None:
    """Render latency-quality scatter when both values exist."""
    latency_column = "average_latency_seconds"
    if benchmark_display.empty or metric not in benchmark_display.columns or latency_column not in benchmark_display.columns:
        st.info("Latency and selected metric are not both available.")
        return
    chart = benchmark_display[["label", latency_column, metric]].copy()
    chart[latency_column] = pd.to_numeric(chart[latency_column], errors="coerce")
    chart[metric] = pd.to_numeric(chart[metric], errors="coerce")
    chart = chart.dropna(subset=[latency_column, metric])
    if chart.empty:
        st.info("Latency and selected metric are not both available.")
        return
    st.scatter_chart(chart, x=latency_column, y=metric, color="label")


def render_comparison_metric_profile_chart(benchmark_display: pd.DataFrame, selected_metric: str) -> None:
    """Render a compact multi-metric profile for all selected runs."""
    if benchmark_display.empty:
        st.info("No benchmark metrics are available for plotting.")
        return
    metric_columns = comparison_numeric_metric_columns(benchmark_display)
    preferred = [
        selected_metric,
        "mcq_accuracy",
        "token_f1",
        "exact_match",
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "ndcg",
        "map",
        "invalid_response_rate",
        "average_latency_seconds",
    ]
    chosen = []
    for column in preferred:
        if column in metric_columns and column not in chosen:
            chosen.append(column)
    for column in metric_columns:
        if column not in chosen:
            chosen.append(column)
        if len(chosen) >= 6:
            break
    if not chosen:
        st.info("No numeric benchmark metrics are available for plotting.")
        return
    chart = benchmark_display[["label", *chosen]].copy()
    for column in chosen:
        chart[column] = pd.to_numeric(chart[column], errors="coerce")
    chart = chart.dropna(how="all", subset=chosen)
    if chart.empty:
        st.info("No numeric benchmark metrics are available for plotting.")
        return
    st.bar_chart(chart, x="label", y=chosen)


def render_multi_run_comparison_downloads(
    ranking_display: pd.DataFrame,
    benchmark_matrix: pd.DataFrame,
    metric_rankings: pd.DataFrame,
    pairwise: pd.DataFrame,
) -> None:
    """Render table downloads without crowding the paper-facing comparison view."""
    all_metric_download_cols = st.columns(3)
    all_metric_download_cols[0].download_button(
        "Download all metrics CSV",
        data=dataframe_to_csv_bytes(benchmark_matrix),
        file_name="comparison_all_benchmark_metrics.csv",
        mime="text/csv",
        disabled=benchmark_matrix.empty,
        key="download_comparison_all_metrics_csv",
    )
    all_metric_download_cols[1].download_button(
        "Download all metrics LaTeX",
        data=dataframe_to_latex_bytes(benchmark_matrix),
        file_name="comparison_all_benchmark_metrics.tex",
        mime="text/x-tex",
        disabled=benchmark_matrix.empty,
        key="download_comparison_all_metrics_latex",
    )
    all_metric_download_cols[2].download_button(
        "Download all metrics Markdown",
        data=dataframe_to_markdown_bytes(benchmark_matrix),
        file_name="comparison_all_benchmark_metrics.md",
        mime="text/markdown",
        disabled=benchmark_matrix.empty,
        key="download_comparison_all_metrics_markdown",
    )

    metric_winner_download_cols = st.columns(3)
    metric_winner_download_cols[0].download_button(
        "Download metric winners CSV",
        data=dataframe_to_csv_bytes(metric_rankings),
        file_name="comparison_metric_winners.csv",
        mime="text/csv",
        disabled=metric_rankings.empty,
        key="download_comparison_metric_winners_csv",
    )
    metric_winner_download_cols[1].download_button(
        "Download metric winners LaTeX",
        data=dataframe_to_latex_bytes(metric_rankings),
        file_name="comparison_metric_winners.tex",
        mime="text/x-tex",
        disabled=metric_rankings.empty,
        key="download_comparison_metric_winners_latex",
    )
    metric_winner_download_cols[2].download_button(
        "Download metric winners Markdown",
        data=dataframe_to_markdown_bytes(metric_rankings),
        file_name="comparison_metric_winners.md",
        mime="text/markdown",
        disabled=metric_rankings.empty,
        key="download_comparison_metric_winners_markdown",
    )

    selected_metric_download_cols = st.columns(6)
    selected_metric_download_cols[0].download_button(
        "Download selected ranking CSV",
        data=dataframe_to_csv_bytes(ranking_display),
        file_name="comparison_ranking.csv",
        mime="text/csv",
        key="download_comparison_ranking_csv",
    )
    selected_metric_download_cols[1].download_button(
        "Download selected ranking LaTeX",
        data=dataframe_to_latex_bytes(ranking_display),
        file_name="comparison_ranking.tex",
        mime="text/x-tex",
        key="download_comparison_ranking_latex",
    )
    selected_metric_download_cols[2].download_button(
        "Download selected ranking Markdown",
        data=dataframe_to_markdown_bytes(ranking_display),
        file_name="comparison_ranking.md",
        mime="text/markdown",
        key="download_comparison_ranking_markdown",
    )
    selected_metric_download_cols[3].download_button(
        "Download pairwise CSV",
        data=dataframe_to_csv_bytes(pairwise),
        file_name="comparison_pairwise.csv",
        mime="text/csv",
        disabled=pairwise.empty,
        key="download_comparison_pairwise_csv",
    )
    selected_metric_download_cols[4].download_button(
        "Download pairwise LaTeX",
        data=dataframe_to_latex_bytes(pairwise),
        file_name="comparison_pairwise.tex",
        mime="text/x-tex",
        disabled=pairwise.empty,
        key="download_comparison_pairwise_latex",
    )
    selected_metric_download_cols[5].download_button(
        "Download pairwise Markdown",
        data=dataframe_to_markdown_bytes(pairwise),
        file_name="comparison_pairwise.md",
        mime="text/markdown",
        disabled=pairwise.empty,
        key="download_comparison_pairwise_markdown",
    )


def render_results_benchmark_summary(filtered: pd.DataFrame) -> None:
    """Show which benchmarks were checked across the visible leaderboard rows."""
    rows: dict[str, dict[str, Any]] = {}
    for _, row in filtered.iterrows():
        checked = split_csv_cell(row.get("benchmark_id"))
        computed = set(split_csv_cell(row.get("computed_benchmarks")))
        metrics = split_csv_cell(row.get("benchmark_metrics"))
        for benchmark in checked:
            entry = rows.setdefault(
                benchmark,
                {
                    "Benchmark checked": benchmark,
                    "Visible runs": 0,
                    "Computed runs": 0,
                    "Metrics emitted": set(),
                },
            )
            entry["Visible runs"] += 1
            if benchmark in computed:
                entry["Computed runs"] += 1
            entry["Metrics emitted"].update(metrics)

    if not rows:
        st.info("No benchmark selections are available for the visible runs.")
        return

    summary_rows = []
    for entry in rows.values():
        visible = int(entry["Visible runs"] or 0)
        computed = int(entry["Computed runs"] or 0)
        summary_rows.append(
            {
                "Benchmark checked": entry["Benchmark checked"],
                "Visible runs": visible,
                "Computed runs": computed,
                "Status": "all computed" if visible and computed == visible else f"{computed}/{visible} computed",
                "Metrics emitted": ", ".join(sorted(entry["Metrics emitted"])),
            }
        )
    st.markdown("**Benchmarks checked in visible runs**")
    st.dataframe(
        arrow_safe_dataframe(pd.DataFrame(summary_rows).sort_values("Benchmark checked")),
        width="stretch",
        hide_index=True,
    )


def split_csv_cell(value: Any) -> list[str]:
    """Split comma-separated dashboard cells into clean labels."""
    if value is None:
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def render_technique_library_page(registries: dict[str, dict[str, Any]]) -> None:
    """Render the searchable text-only RAG technique catalog."""
    st.title("Technique Library")
    st.caption("Browse implemented, experimental, coming soon, and plugin-required text-only RAG techniques.")

    rows = technique_library_rows(registries)
    if not rows:
        st.info("No techniques are registered yet.")
        return

    controls = st.columns([2, 1, 1])
    search = controls[0].text_input("Search", key="technique_library_search")
    categories = sorted({row["Category"] for row in rows if row["Category"]})
    statuses = sorted({row["Status"] for row in rows if row["Status"]})
    category_filter = controls[1].selectbox(
        "Category",
        ["All", *categories],
        key="technique_library_category",
    )
    status_filter = controls[2].selectbox(
        "Status",
        ["All", *statuses],
        key="technique_library_status",
    )

    filtered_rows = rows
    if search.strip():
        query = search.strip().lower()
        filtered_rows = [
            row
            for row in filtered_rows
            if query in " ".join(str(value).lower() for value in row.values())
        ]
    if category_filter != "All":
        filtered_rows = [row for row in filtered_rows if row["Category"] == category_filter]
    if status_filter != "All":
        filtered_rows = [row for row in filtered_rows if row["Status"] == status_filter]

    st.dataframe(
        arrow_safe_dataframe(pd.DataFrame(filtered_rows)),
        width="stretch",
        hide_index=True,
    )


def render_results_plots(filtered: pd.DataFrame) -> None:
    """Render paper-oriented plots for the filtered results table."""
    if filtered.empty:
        st.info("No filtered rows available for plots.")
        return

    plot_df = paper_leaderboard(filtered)
    quality_metric = choose_quality_metric(plot_df)
    if not quality_metric:
        st.info("No numeric quality metric is available for plotting.")
        return

    plot_cols = st.columns(2)
    with plot_cols[0]:
        st.subheader("Technique vs metric")
        if "technique" in plot_df.columns:
            technique_chart = (
                plot_df.assign(**{quality_metric: pd.to_numeric(plot_df[quality_metric], errors="coerce")})
                .groupby("technique", dropna=False)[quality_metric]
                .mean()
                .reset_index()
            )
            st.bar_chart(technique_chart, x="technique", y=quality_metric)
    with plot_cols[1]:
        st.subheader("Latency vs quality")
        if "latency" in plot_df.columns:
            scatter_df = plot_df[["technique", "latency", quality_metric]].copy()
            scatter_df["latency"] = pd.to_numeric(scatter_df["latency"], errors="coerce")
            scatter_df[quality_metric] = pd.to_numeric(scatter_df[quality_metric], errors="coerce")
            scatter_df = scatter_df.dropna(subset=["latency", quality_metric])
            if not scatter_df.empty:
                st.scatter_chart(scatter_df, x="latency", y=quality_metric, color="technique")

    retrieval_cols = [column for column in ("recall@k", "precision@k", "mrr", "ndcg", "map") if column in plot_df.columns]
    if retrieval_cols:
        st.subheader("Retrieval metric comparison")
        retrieval_means = pd.DataFrame(
            {
                "metric": retrieval_cols,
                "mean": [pd.to_numeric(plot_df[column], errors="coerce").mean() for column in retrieval_cols],
            }
        )
        st.bar_chart(retrieval_means, x="metric", y="mean")

    faith_security_cols = [
        column
        for column in (
            "citation_coverage",
            "citation_overlap_score",
            "unsupported_answer_flag",
            "warning_rate",
            "security_warning_rate",
            "suspicious_chunk_rate",
            "trust_warning_rate",
            "privacy_warning_rate",
        )
        if column in plot_df.columns and pd.to_numeric(plot_df[column], errors="coerce").notna().any()
    ]
    if faith_security_cols:
        st.subheader("Faithfulness / security metric comparison")
        faith_means = pd.DataFrame(
            {
                "metric": faith_security_cols,
                "mean": [pd.to_numeric(plot_df[column], errors="coerce").mean() for column in faith_security_cols],
            }
        )
        st.bar_chart(faith_means, x="metric", y="mean")

    if "dataset" in plot_df.columns:
        st.subheader("Dataset-wise comparison")
        dataset_chart = (
            plot_df.assign(**{quality_metric: pd.to_numeric(plot_df[quality_metric], errors="coerce")})
            .groupby("dataset", dropna=False)[quality_metric]
            .mean()
            .reset_index()
        )
        st.bar_chart(dataset_chart, x="dataset", y=quality_metric)


def render_benchmark_library_page(registries: dict[str, dict[str, Any]]) -> None:
    """Render the searchable benchmark protocol catalog."""
    st.title("Benchmark Library")
    st.caption("Browse implemented, experimental, and coming soon text-only RAG benchmark protocols.")

    rows = benchmark_library_rows(registries)
    if not rows:
        st.info("No benchmarks are registered yet.")
        return

    controls = st.columns([2, 1, 1])
    search = controls[0].text_input("Search", key="benchmark_library_search")
    categories = sorted({row["Category"] for row in rows if row["Category"]})
    statuses = sorted({row["Status"] for row in rows if row["Status"]})
    category_filter = controls[1].selectbox(
        "Category",
        ["All", *categories],
        key="benchmark_library_category",
    )
    status_filter = controls[2].selectbox(
        "Status",
        ["All", *statuses],
        key="benchmark_library_status",
    )

    filtered_rows = rows
    if search.strip():
        query = search.strip().lower()
        filtered_rows = [
            row
            for row in filtered_rows
            if query in " ".join(str(value).lower() for value in row.values())
        ]
    if category_filter != "All":
        filtered_rows = [row for row in filtered_rows if row["Category"] == category_filter]
    if status_filter != "All":
        filtered_rows = [row for row in filtered_rows if row["Status"] == status_filter]

    st.dataframe(
        arrow_safe_dataframe(pd.DataFrame(filtered_rows)),
        width="stretch",
        hide_index=True,
    )


def render_settings_page(
    project_root: Path,
    settings: dict[str, Any],
    registries: dict[str, dict[str, Any]],
) -> None:
    """Render editable user defaults."""
    st.title("Settings")
    st.caption("Save UI defaults in configs/user_settings.yaml.")
    st.info("API keys are not saved here. Use .env or the Run Experiment password input.")

    dataset_options = [
        dataset
        for dataset in registry_names(registries["datasets"], "datasets")
        if is_implemented_dataset(dataset, registries)
    ] or registry_names(registries["datasets"], "datasets")
    technique_options = [
        technique
        for technique in registry_names(registries["techniques"], "techniques")
        if is_implemented_technique(technique, registries)
    ]
    benchmark_options = [
        benchmark
        for benchmark in registry_names(registries["benchmarks"], "benchmarks")
        if is_implemented_benchmark(benchmark, registries)
    ]
    embedding_options = registry_item_ids(
        registries.get("embeddings", {}),
        "embeddings",
        fallback=[str(settings["default_embedding_model"])],
    )
    reranker_options = registry_item_ids(
        registries.get("rerankers", {}),
        "rerankers",
        fallback=["none", str(settings["default_reranker_model"])],
    )

    with st.container(border=True):
        cols = st.columns(2)
        default_dataset = cols[0].selectbox(
            "Default dataset",
            dataset_options,
            index=option_index(
                dataset_options,
                str(settings["default_dataset"]),
            ),
        )
        default_benchmark = cols[1].selectbox(
            "Default benchmark",
            benchmark_options,
            index=option_index(
                benchmark_options,
                str(settings["default_benchmark"]),
            ),
        )
        default_technique = cols[0].selectbox(
            "Default technique",
            technique_options,
            index=option_index(
                technique_options,
                str(settings["default_technique"]),
            ),
        )
        default_generator_mode = cols[1].selectbox(
            "Default generator provider",
            PROVIDER_ORDER,
            format_func=display_generator_mode,
            index=option_index(
                list(PROVIDER_ORDER),
                str(settings["default_generator_mode"]),
            ),
        )
        saved_generator_models = dict(settings.get("default_generator_models") or {})
        with st.expander("Default model per provider", expanded=False):
            default_generator_models = {}
            model_cols = st.columns(2)
            for index, provider in enumerate(PROVIDER_ORDER):
                if provider == "mock":
                    default_generator_models[provider] = "mock"
                    continue
                default_generator_models[provider] = model_cols[index % 2].text_input(
                    f"{display_generator_mode(provider)} model",
                    value=str(saved_generator_models.get(provider) or ""),
                    placeholder=generator_model_placeholder(provider),
                    key=f"settings_default_model_{provider}",
                )
            default_custom_generator_base_url = st.text_input(
                "Custom generator base URL",
                value=str(settings.get("default_custom_generator_base_url") or "http://localhost:1234/v1"),
            )
        default_embedding_model = cols[0].selectbox(
            "Default embedding model",
            embedding_options,
            format_func=lambda value: display_registry_item(
                value,
                registries.get("embeddings", {}),
                "embeddings",
            ),
            index=option_index(embedding_options, str(settings["default_embedding_model"])),
        )
        default_reranker_model = cols[1].selectbox(
            "Default reranker model",
            reranker_options,
            format_func=lambda value: display_registry_item(
                value,
                registries.get("rerankers", {}),
                "rerankers",
            ),
            index=option_index(reranker_options, str(settings["default_reranker_model"])),
        )
        default_chunk_size = cols[1].number_input(
            "Default chunk size",
            min_value=1,
            max_value=5000,
            value=int(settings["default_chunk_size"]),
            step=50,
        )
        default_overlap = cols[0].number_input(
            "Default overlap",
            min_value=0,
            max_value=4999,
            value=int(settings["default_overlap"]),
            step=10,
        )
        default_top_k = cols[1].number_input(
            "Default top-k",
            min_value=1,
            max_value=50,
            value=int(settings["default_top_k"]),
            step=1,
        )
        default_sample_size = cols[0].number_input(
            "Default sample size",
            min_value=1,
            value=int(settings["default_sample_size"]),
            step=1,
        )
        default_temperature = cols[1].number_input(
            "Default temperature",
            min_value=0.0,
            max_value=2.0,
            value=float(settings["default_temperature"]),
            step=0.1,
        )
        default_max_tokens = cols[0].number_input(
            "Default max tokens",
            min_value=1,
            max_value=4096,
            value=int(settings["default_max_tokens"]),
            step=64,
        )

        if st.button("Save Settings", type="primary"):
            try:
                path = save_user_settings(
                    project_root,
                    {
                        "default_dataset": default_dataset,
                        "default_benchmark": default_benchmark,
                        "default_technique": default_technique,
                        "default_embedding_model": default_embedding_model,
                        "default_generator_mode": default_generator_mode,
                        "default_generator_models": default_generator_models,
                        "default_openrouter_model": default_generator_models.get("openrouter", ""),
                        "default_custom_generator_base_url": default_custom_generator_base_url,
                        "default_custom_generator_api_style": "openai_chat_completions",
                        "default_reranker_model": default_reranker_model,
                        "default_chunk_size": int(default_chunk_size),
                        "default_overlap": int(default_overlap),
                        "default_top_k": int(default_top_k),
                        "default_sample_size": int(default_sample_size),
                        "default_temperature": float(default_temperature),
                        "default_max_tokens": int(default_max_tokens),
                    },
                )
            except SettingsError as exc:
                st.error(str(exc))
            else:
                st.success(f"Saved settings to {path}.")


def render_custom_plugin_page(project_root: Path) -> None:
    """Upload, validate, and test custom RAG technique plugins."""
    st.title("Custom Technique Upload")
    st.caption("Load local custom RAG techniques from the project plugins folder.")

    plugins_dir = project_root / "plugins"
    plugins_dir.mkdir(parents=True, exist_ok=True)

    st.warning(
        "Only test plugins you trust. Testing imports and runs local Python code from "
        "technique.py."
    )

    with st.container(border=True):
        upload_cols = st.columns(2)
        plugin_name = upload_cols[0].text_input("Plugin folder name", value="my_custom_rag")
        manifest_file = upload_cols[1].file_uploader(
            "manifest.yaml",
            type=["yaml", "yml"],
            key="custom_manifest_upload",
        )
        technique_file = st.file_uploader(
            "technique.py",
            type=["py"],
            key="custom_technique_upload",
        )

        if st.button("Upload Plugin"):
            if manifest_file is None or technique_file is None:
                st.error("Upload both manifest.yaml and technique.py.")
            else:
                try:
                    plugin_dir = get_plugin_dir(plugins_dir, plugin_name.strip())
                    plugin_dir.mkdir(parents=True, exist_ok=True)
                    (plugin_dir / "manifest.yaml").write_bytes(manifest_file.getvalue())
                    (plugin_dir / "technique.py").write_bytes(technique_file.getvalue())
                    manifest = validate_plugin_files(plugin_dir)
                except PluginValidationError as exc:
                    st.error(str(exc))
                else:
                    st.success(f"Plugin '{plugin_dir.name}' uploaded and validated.")
                    st.json(manifest)

    plugins = discover_plugins(plugins_dir)
    with st.container(border=True):
        st.subheader("Installed custom plugins")
        if not plugins:
            st.write("No valid custom plugins found yet.")
            return

        plugin_options = {plugin["name"]: plugin for plugin in plugins}
        selected_plugin_name = st.selectbox("Plugin to test", list(plugin_options))
        selected_plugin = plugin_options[selected_plugin_name]
        st.json(selected_plugin["manifest"])

        question = st.text_input(
            "ToyRAG-Demo test question",
            value="How do solar panels make electricity?",
        )
        if st.button("Test Custom Technique"):
            try:
                paths = asset_paths(
                    project_root,
                    "toyrag_demo",
                    300,
                    50,
                    DEFAULT_EMBEDDING_MODEL,
                )
                result = run_plugin_query(
                    selected_plugin["path"],
                    question,
                    {
                        "dataset_id": "toyrag_demo",
                        "corpus_path": paths["corpus"],
                        "queries_path": paths["queries"],
                        "qrels_path": paths["qrels"],
                        "chunk_path": paths["chunk"],
                        "index_path": paths["bm25"],
                        "dense_index_path": paths["faiss_index"],
                        "dense_metadata_path": paths["faiss_metadata"],
                        "top_k": 5,
                    },
                )
            except PluginValidationError as exc:
                st.error(str(exc))
            else:
                st.success("Plugin returned a valid RAG result.")
                st.write(result["answer"])
                st.json(result["metadata"])
                if result["retrieved_docs"]:
                    st.dataframe(
                        arrow_safe_dataframe(pd.DataFrame(result["retrieved_docs"])),
                        width="stretch",
                    )


def render_dashboard_page(
    project_root: Path,
    dataset_names: list[str],
    technique_names: list[str],
    benchmark_names: list[str],
) -> None:
    """Render a compact landing/status page."""
    st.title("TextRAG-Lab")
    st.caption("Text-only RAG benchmarking workspace")

    cols = st.columns(5)
    for index, folder in enumerate(("datasets", "chunks", "indexes", "runs", "plugins")):
        path = project_root / folder
        cols[index].metric(folder.title(), "Ready" if path.exists() else "Missing")

    with st.container(border=True):
        registry_cols = st.columns(3)
        registry_cols[0].subheader("Datasets")
        registry_cols[0].table({"name": dataset_names})
        registry_cols[1].subheader("Techniques")
        registry_cols[1].table({"name": technique_names})
        registry_cols[2].subheader("Benchmarks")
        registry_cols[2].table({"name": benchmark_names})


def dataset_name_to_id(dataset_statuses: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Return display-name to dataset-id mapping."""
    return {
        str(dataset["name"]): str(dataset["id"])
        for dataset in dataset_statuses.values()
    }


def filter_dataset_statuses(
    dataset_statuses: dict[str, dict[str, Any]],
    registries: dict[str, dict[str, Any]],
    status_filter: str,
) -> dict[str, dict[str, Any]]:
    """Return dataset statuses filtered by registry implementation status."""
    if status_filter == "All":
        return dataset_statuses
    return {
        dataset_id: dataset
        for dataset_id, dataset in dataset_statuses.items()
        if dataset_catalog_status(str(dataset["name"]), registries) == status_filter
    }


def get_run_defaults(
    settings: dict[str, Any],
    dataset_options: dict[str, str],
    registries: dict[str, dict[str, Any]],
    technique_options: list[str],
    benchmark_options: list[str],
) -> dict[str, Any]:
    """Return defaults for the Run Experiment form."""
    saved_dataset = str(settings["default_dataset"])
    default_dataset = (
        saved_dataset
        if saved_dataset in dataset_options
        else next(iter(dataset_options), "")
    )
    recommended_techniques = recommended_techniques_for_dataset(
        default_dataset,
        registries,
        technique_options,
    )
    saved_technique = str(settings["default_technique"])
    default_technique = (
        saved_technique
        if saved_technique in technique_options
        else recommended_techniques[0]
        if recommended_techniques
        else next(iter(technique_options), "")
    )
    recommended_benchmarks = recommended_benchmarks_for_dataset(
        default_dataset,
        registries,
    )
    saved_benchmark = str(settings["default_benchmark"])
    default_benchmark = (
        saved_benchmark
        if saved_benchmark in benchmark_options
        else recommended_benchmarks[0]
        if recommended_benchmarks
        else next(iter(benchmark_options), "")
    )

    return {
        "dataset_name": default_dataset,
        "benchmark_id": default_benchmark,
        "sample_size": int(settings["default_sample_size"]),
        "technique_id": default_technique,
        "retriever_type": default_retriever_value(default_technique),
        "embedding_model": str(settings["default_embedding_model"]),
        "top_k": int(settings["default_top_k"]),
        "candidate_count": 20,
        "hypothetical_max_tokens": 256,
        "compression_mode": "extractive_sentence",
        "max_context_tokens": 160,
        "compression_ratio": 0.5,
        "max_iterations": 2,
        "top_k_per_iteration": 5,
        "query_refinement_mode": "keyword_refine",
        "evidence_merge_mode": "deduplicate",
        "final_top_k": 5,
        "decomposition_mode": "rule_based",
        "max_subquestions": 3,
        "top_k_per_subquestion": 3,
        "evidence_check_mode": "lexical_overlap",
        "correction_mode": "rewrite_query",
        "max_correction_rounds": 1,
        "sufficiency_threshold": 0.20,
        "top_k_initial": 5,
        "top_k_corrected": 5,
        "verifier_mode": "lexical_overlap",
        "verification_threshold": 0.25,
        "max_revision_rounds": 1,
        "verification_failure_action": "revise_answer",
        "retrieval_decision_mode": "always_retrieve",
        "critique_mode": "lexical_overlap",
        "revision_mode": "revise_once",
        "support_threshold": 0.25,
        "confidence_mode": "combined",
        "abstention_policy": "abstain_below_threshold",
        "confidence_threshold": 0.35,
        "warning_threshold": 0.50,
        "include_confidence_in_answer": False,
        "injection_scan_mode": "rule_based",
        "defense_action": "remove_suspicious_chunks",
        "injection_threshold": 0.35,
        "include_security_report": True,
        "trust_scoring_mode": "combined",
        "trust_action": "downrank_low_trust",
        "trust_threshold": 0.40,
        "include_trust_report": True,
        "simulated_user_role": "public",
        "access_policy_mode": "combined",
        "unauthorized_action": "remove_unauthorized_chunks",
        "sensitivity_threshold": 0.50,
        "include_privacy_report": True,
        "seed_retrieval_backend": "bm25",
        "seed_top_k": 5,
        "graph_expansion_depth": 1,
        "max_graph_neighbors": 5,
        "graph_node_mode": "combined",
        "graph_scoring_mode": "combined",
        "final_context_k": 8,
        "max_terms_per_chunk": 20,
        "max_chunk_edges": 10,
        "raptor_retrieval_mode": "combined",
        "grouping_mode": "sequential_grouping",
        "summary_mode": "extractive",
        "group_size": 5,
        "max_levels": 2,
        "summary_top_k": 3,
        "leaf_top_k": 5,
        "agent_planning_mode": "rule_based_plan",
        "max_agent_steps": 3,
        "default_retrieval_backend": "bm25",
        "allow_query_rewrite": True,
        "allow_context_compression": False,
        "allow_evidence_verification": False,
        "allow_confidence_check": False,
        "stopping_policy": "stop_after_max_steps",
        "top_k_per_step": 5,
        "reranker_model": str(settings["default_reranker_model"]),
        "chunk_size": int(settings["default_chunk_size"]),
        "overlap": int(settings["default_overlap"]),
        "generator_mode": str(settings["default_generator_mode"]),
        "generator_model": default_generator_model(settings),
        "generator_base_url": (
            str(settings.get("default_custom_generator_base_url") or "")
            if str(settings["default_generator_mode"]) == "custom"
            else DEFAULT_OLLAMA_URL
            if str(settings["default_generator_mode"]) == "ollama"
            else None
        ),
        "generator_api_style": (
            str(settings.get("default_custom_generator_api_style") or "openai_chat_completions")
            if str(settings["default_generator_mode"]) == "custom"
            else None
        ),
        "random_seed": DEFAULT_RANDOM_SEED,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "temperature": float(settings["default_temperature"]),
        "max_tokens": int(settings["default_max_tokens"]),
        "bm25_weight": 0.5,
        "dense_weight": 0.5,
    }


def simulation_config_yaml_bytes(config: ExperimentConfig) -> bytes:
    """Return the current run configuration as a downloadable YAML batch."""
    payload = {
        "schema_version": 1,
        "simulations": [
            {
                "name": simulation_name(config),
                "config": config.to_dict(),
            }
        ],
    }
    return yaml.safe_dump(payload, sort_keys=False).encode("utf-8")


def simulation_batch_template_yaml_bytes(config: ExperimentConfig) -> bytes:
    """Return an editable YAML template for multi-run simulation batches."""
    base = config.to_dict()
    template = {
        "schema_version": 1,
        "notes": "Duplicate or edit simulations. Use sample_size: full to run every prepared query.",
        "simulations": [
            {
                "name": simulation_name(config),
                "config": base,
            },
            {
                "name": f"{base.get('dataset_id', 'dataset')}_dense",
                "config": {
                    **base,
                    "technique_id": "Dense-RAG",
                    "retriever_type": "dense",
                },
            },
            {
                "name": f"{base.get('dataset_id', 'dataset')}_hybrid",
                "config": {
                    **base,
                    "technique_id": "Hybrid-RAG",
                    "retriever_type": "hybrid",
                },
            },
        ],
    }
    return yaml.safe_dump(template, sort_keys=False).encode("utf-8")


def parse_simulation_upload(
    uploaded_file: Any,
    base_config: ExperimentConfig,
    project_root: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse uploaded YAML/JSON simulation configs."""
    try:
        text = uploaded_file.getvalue().decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        return [], [f"Could not read upload as UTF-8 text: {exc}"]

    try:
        if str(getattr(uploaded_file, "name", "")).lower().endswith(".json"):
            payload = json.loads(text)
        else:
            payload = yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        return [], [f"Could not parse simulation configuration: {exc}"]

    entries = normalize_simulation_entries(payload)
    if not entries:
        return [], ["No simulations found. Upload one config or a simulations list."]

    batch_id, batch_name = uploaded_batch_metadata(payload, uploaded_file)
    st.session_state["uploaded_simulation_batch_id"] = batch_id
    st.session_state["uploaded_simulation_batch_name"] = batch_name

    simulations: list[dict[str, Any]] = []
    errors: list[str] = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            errors.append(f"Simulation {index} must be a mapping/object.")
            continue
        try:
            simulation = make_uploaded_simulation(entry, index, base_config, project_root)
        except (TypeError, ValueError) as exc:
            errors.append(f"Simulation {index}: {exc}")
            continue
        simulations.append(simulation)
    return simulations, errors


def uploaded_batch_metadata(payload: Any, uploaded_file: Any) -> tuple[str, str]:
    """Return a display batch name for an uploaded simulation file."""
    if isinstance(payload, dict):
        raw_id = str(payload.get("batch_id") or "").strip()
        raw_name = str(payload.get("batch_name") or payload.get("name") or "").strip()
    else:
        raw_id = ""
        raw_name = ""
    upload_name = Path(str(getattr(uploaded_file, "name", "simulation_batch"))).stem
    batch_id = safe_batch_id(raw_id or upload_name)
    batch_name = raw_name or upload_name.replace("_", " ").strip() or batch_id
    return batch_id, batch_name


def new_simulation_batch_id(batch_name: str) -> str:
    """Return a fresh batch id for one click of Run uploaded simulations."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    prefix = safe_batch_id(batch_name) or "simulation_batch"
    return f"{prefix}_{timestamp}"


def safe_batch_id(value: str) -> str:
    """Return a compact filesystem/table-safe batch identifier."""
    normalized = "".join(char.lower() if char.isalnum() else "_" for char in value.strip())
    normalized = "_".join(part for part in normalized.split("_") if part)
    return normalized or datetime.now().strftime("batch_%Y%m%d_%H%M%S")


def normalize_simulation_entries(payload: Any) -> list[Any]:
    """Return simulation entries from supported upload shapes."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("simulations", "configs", "experiments", "runs"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        if isinstance(payload.get("config"), dict):
            return [payload]
        return [payload]
    return []


def make_uploaded_simulation(
    entry: dict[str, Any],
    index: int,
    base_config: ExperimentConfig,
    project_root: Path,
) -> dict[str, Any]:
    """Build one uploaded simulation item from a mapping."""
    raw_config = entry.get("config") if isinstance(entry.get("config"), dict) else entry
    if not isinstance(raw_config, dict):
        raise ValueError("config must be a mapping/object.")

    merged = base_config.to_dict()
    if "api_key" in entry or "api_key" in raw_config:
        raise ValueError(
            "api_key is not accepted in simulation files. Use the temporary GUI field "
            "or the selected provider's environment variable."
        )
    for key, value in raw_config.items():
        if key in {"api_key", "name", "notes", "description"}:
            continue
        merged[key] = value

    if isinstance(merged.get("benchmark_ids"), str):
        merged["benchmark_ids"] = [
            item.strip()
            for item in str(merged["benchmark_ids"]).split(",")
            if item.strip()
        ]
    if not merged.get("benchmark_ids"):
        merged["benchmark_ids"] = [
            item.strip()
            for item in str(merged.get("benchmark_id", "")).split(",")
            if item.strip()
        ]
    if merged.get("benchmark_ids"):
        merged["benchmark_id"] = ", ".join(str(item) for item in merged["benchmark_ids"])

    sample_size = merged.get("sample_size")
    if isinstance(sample_size, str) and sample_size.strip().lower() in {"full", "all"}:
        available = count_available_questions(
            project_root,
            str(merged.get("dataset_id", "")),
            str(merged.get("dataset_mode") or "mini"),
        )
        if not available:
            raise ValueError("sample_size is full/all, but no prepared queries were found.")
        merged["sample_size"] = available
    merged["generator_mode"] = canonical_provider_id(merged.get("generator_mode", "mock"))
    coerce_experiment_config_values(merged)

    field_names = set(ExperimentConfig.__dataclass_fields__)
    filtered = {key: value for key, value in merged.items() if key in field_names}
    missing = [
        name
        for name in field_names
        if name not in filtered
        and ExperimentConfig.__dataclass_fields__[name].default is ExperimentConfig.__dataclass_fields__[name].default_factory
    ]
    if missing:
        raise ValueError("missing required fields: " + ", ".join(sorted(missing)))

    config = ExperimentConfig(**filtered)
    try:
        config.to_dict()
    except GeneratorError as exc:
        raise ValueError(str(exc)) from exc
    return {
        "name": str(entry.get("name") or raw_config.get("name") or simulation_name(config, index)),
        "config": config,
        "api_key": None,
    }


def simulation_name(config: ExperimentConfig, index: int | None = None) -> str:
    """Return a compact simulation label."""
    prefix = f"simulation_{index}" if index else "simulation"
    return f"{prefix}_{config.dataset_id}_{config.technique_id}".replace(" ", "_")


def coerce_experiment_config_values(values: dict[str, Any]) -> None:
    """Coerce common hand-edited YAML/JSON strings to config value types."""
    int_fields = {
        "chunk_size",
        "overlap",
        "top_k",
        "sample_size",
        "random_seed",
        "candidate_count",
        "hypothetical_max_tokens",
        "max_context_tokens",
        "max_iterations",
        "top_k_per_iteration",
        "final_top_k",
        "max_subquestions",
        "top_k_per_subquestion",
        "max_correction_rounds",
        "top_k_initial",
        "top_k_corrected",
        "max_revision_rounds",
        "seed_top_k",
        "graph_expansion_depth",
        "max_graph_neighbors",
        "final_context_k",
        "max_terms_per_chunk",
        "max_chunk_edges",
        "group_size",
        "max_levels",
        "summary_top_k",
        "leaf_top_k",
        "max_agent_steps",
        "top_k_per_step",
    }
    float_fields = {
        "temperature",
        "compression_ratio",
        "sufficiency_threshold",
        "verification_threshold",
        "support_threshold",
        "confidence_threshold",
        "warning_threshold",
        "injection_threshold",
        "trust_threshold",
        "sensitivity_threshold",
        "bm25_weight",
        "dense_weight",
    }
    bool_fields = {
        "include_confidence_in_answer",
        "include_security_report",
        "include_trust_report",
        "include_privacy_report",
        "allow_query_rewrite",
        "allow_context_compression",
        "allow_evidence_verification",
        "allow_confidence_check",
    }
    for key in int_fields & values.keys():
        if isinstance(values[key], str):
            values[key] = int(values[key].strip().replace(",", ""))
    for key in float_fields & values.keys():
        if isinstance(values[key], str):
            values[key] = float(values[key].strip())
    for key in bool_fields & values.keys():
        if isinstance(values[key], str):
            normalized = values[key].strip().lower()
            if normalized in {"true", "yes", "1", "on"}:
                values[key] = True
            elif normalized in {"false", "no", "0", "off"}:
                values[key] = False


def option_index(options: list[str], value: str, fallback: int = 0) -> int:
    """Return the selectbox index for a value."""
    return options.index(value) if value in options else fallback


def registry_item_ids(
    registry: dict[str, Any],
    key: str,
    fallback: list[str] | None = None,
) -> list[str]:
    """Return registry item ids while preserving order and fallbacks."""
    values = [
        str(entry["id"])
        for entry in registry.get(key, [])
        if isinstance(entry, dict) and isinstance(entry.get("id"), str)
    ]
    for value in fallback or []:
        if value and value not in values:
            values.append(value)
    return values


def display_registry_item(
    item_id: str,
    registry: dict[str, Any],
    key: str,
) -> str:
    """Return display name for an id-backed registry entry."""
    entry = get_registry_entry(registry, key, item_id)
    if not entry:
        return item_id
    display_name = str(entry.get("display_name") or item_id)
    provider = str(entry.get("provider") or "")
    status = str(entry.get("status") or "")
    suffix_parts = []
    if provider:
        suffix_parts.append(provider)
    if status and status not in {"implemented", "available"}:
        suffix_parts.append(format_catalog_status(status))
    return f"{display_name} ({', '.join(suffix_parts)})" if suffix_parts else display_name


def generator_mode_for_model(
    model_id: str,
    registries: dict[str, dict[str, Any]],
) -> str:
    """Return generator mode implied by the selected model registry entry."""
    if model_id == "mock":
        return "mock"
    model = get_registry_entry(registries.get("models", {}), "models", model_id)
    return canonical_provider_id(
        model.get("provider_id") or model.get("generator_mode") or model.get("provider") or "mock"
    )


def render_generator_model_selector(
    container: Any,
    generator_mode: str,
    models_registry: dict[str, Any],
    default_model: str,
) -> str:
    """Render provider-filtered presets plus an arbitrary exact model-id path."""
    provider = canonical_provider_id(generator_mode)
    if provider == "mock":
        container.text_input("Model", value="mock", disabled=True, key="run_generator_model_mock")
        return "mock"
    presets = model_presets_for_provider(models_registry, provider)
    preset_ids = [item["id"] for item in presets]
    custom_option = "__custom_model_id__"
    options = [*preset_ids, custom_option]
    initial = default_model if default_model in preset_ids else custom_option
    labels = {item["id"]: item["label"] for item in presets}
    labels[custom_option] = "Custom model ID..."
    selected = container.selectbox(
        "Model",
        options,
        format_func=lambda value: labels.get(value, value),
        index=option_index(options, initial),
        key=f"run_generator_preset_{provider}",
    )
    if selected != custom_option:
        return str(selected)
    return container.text_input(
        "Exact model ID",
        value=default_model if default_model not in preset_ids else "",
        placeholder=generator_model_placeholder(provider),
        key=f"run_generator_custom_model_{provider}",
    ).strip()


def generator_model_placeholder(generator_mode: str) -> str:
    """Return an example model id for a generator backend."""
    return {
        "mock": "No model needed",
        "openrouter": "openai/gpt-4o-mini",
        "ollama": "llama3.1",
        "openai": "Exact OpenAI model ID",
        "gemini": "Exact Gemini model ID",
        "anthropic": "Exact Claude model ID",
        "custom": "Server model ID",
    }.get(generator_mode, "model id")


def generator_api_key_placeholder(generator_mode: str) -> str:
    """Return API key hint text for a generator backend."""
    return {
        "mock": "No API key needed",
        "openai": "Temporary key or OPENAI_API_KEY",
        "gemini": "Temporary key or GEMINI_API_KEY",
        "anthropic": "Temporary key or ANTHROPIC_API_KEY",
        "openrouter": "Temporary key or OPENROUTER_API_KEY",
        "ollama": "Leave blank for local Ollama",
        "custom": "Optional key or CUSTOM_GENERATOR_API_KEY",
    }.get(generator_mode, "Optional API key")


def generator_api_key_label(generator_mode: str) -> str:
    """Return the API key field label for a generator backend."""
    return {
        "mock": "API key (not needed)",
        "openai": "OpenAI API key",
        "gemini": "Gemini API key",
        "anthropic": "Anthropic API key",
        "openrouter": "OpenRouter API key",
        "ollama": "API key (optional)",
        "custom": "API key (optional)",
    }.get(generator_mode, "API key")


def parse_positive_int(value: str) -> tuple[int, bool]:
    """Parse a positive integer from a user-facing text input."""
    normalized = value.strip().replace(",", "")
    if not normalized.isdigit():
        return 1, False
    parsed = int(normalized)
    return parsed, parsed >= 1


def default_benchmarks(
    options: list[str],
    recommended: list[str],
    preferred: str,
) -> list[str]:
    """Return default benchmark selections for the multiselect."""
    if preferred in options:
        return [preferred]
    defaults = [benchmark for benchmark in recommended if benchmark in options]
    if defaults:
        return defaults
    return options[:1]


def display_retriever(value: str) -> str:
    """Format retriever options for the UI."""
    return {
        "none": "None",
        "bm25": "BM25",
        "dense": "Dense FAISS",
        "hybrid": "Hybrid",
    }.get(value, value)


def display_generator_mode(value: str) -> str:
    """Format generator mode options for the UI."""
    return display_provider(value)


def generator_test_success_label(provider: str) -> str:
    return {
        "custom": "Custom",
        "mock": "Mock",
    }.get(canonical_provider_id(provider), display_provider(provider))


def temporary_api_key_state_key(provider: str) -> str:
    return f"temporary_generator_api_key_{canonical_provider_id(provider)}"


def temporary_api_key_for_provider(provider: str) -> str | None:
    value = st.session_state.get(temporary_api_key_state_key(provider))
    return str(value) if value else None


def default_generator_model(settings: dict[str, Any]) -> str:
    provider = canonical_provider_id(settings.get("default_generator_mode", "mock"))
    if provider == "mock":
        return "mock"
    models = settings.get("default_generator_models")
    if isinstance(models, dict) and str(models.get(provider) or "").strip():
        return str(models[provider]).strip()
    if provider == "openrouter":
        return str(settings.get("default_openrouter_model") or "").strip()
    return ""


def plugin_technique_id(plugin: dict[str, Any]) -> str:
    """Return a stable technique id for an installed plugin."""
    return f"plugin:{plugin['name']}"


def display_technique_option(
    technique_id: str,
    plugin_options: dict[str, dict[str, Any]],
    registries: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Format built-in and plugin technique options."""
    plugin = plugin_options.get(technique_id)
    if not plugin:
        if not registries:
            return technique_id
        technique = get_registry_entry(registries["techniques"], "techniques", technique_id)
        display_name = str(technique.get("display_name") or technique_id)
        status = str(technique.get("status") or "")
        if status and status != "implemented":
            return f"{display_name} ({format_catalog_status(status)})"
        return display_name
    manifest = plugin["manifest"]
    return f"{manifest['name']} (plugin v{manifest['version']})"


def display_benchmark_option(
    benchmark_id: str,
    registries: dict[str, dict[str, Any]],
) -> str:
    """Format benchmark options for the run page."""
    benchmark = get_registry_entry(registries["benchmarks"], "benchmarks", benchmark_id)
    display_name = str(benchmark.get("display_name") or benchmark_id)
    status = str(benchmark.get("status") or "")
    if status and status != "implemented":
        return f"{display_name} ({format_catalog_status(status)})"
    return display_name


def technique_option_description(
    technique_id: str,
    registries: dict[str, dict[str, Any]],
    plugin_options: dict[str, dict[str, Any]],
) -> str:
    """Return a built-in or plugin description."""
    plugin = plugin_options.get(technique_id)
    if plugin:
        return str(plugin["manifest"].get("description", "Custom RAG plugin"))
    return technique_description(technique_id, registries)


def plugin_manifest_value(
    plugin: dict[str, Any] | None,
    field: str,
) -> str | None:
    """Return one manifest string value for config persistence."""
    if not plugin:
        return None
    value = plugin["manifest"].get(field)
    return str(value) if value is not None else None


def is_implemented_technique(
    technique_id: str,
    registries: dict[str, dict[str, Any]],
) -> bool:
    """Return whether a built-in technique is implemented and runnable."""
    technique = get_registry_entry(registries["techniques"], "techniques", technique_id)
    return (
        str(technique.get("status")) == "implemented"
        and technique_id in SUPPORTED_TECHNIQUES
    )


def dataset_catalog_status(
    dataset_name: str,
    registries: dict[str, dict[str, Any]],
) -> str:
    """Return dataset registry status."""
    dataset = get_registry_entry(registries["datasets"], "datasets", dataset_name)
    return str(dataset.get("status") or "coming_soon")


def is_implemented_dataset(
    dataset_name: str,
    registries: dict[str, dict[str, Any]],
) -> bool:
    """Return whether a dataset has a working local preparation path."""
    return dataset_catalog_status(dataset_name, registries) == "implemented"


def display_dataset_option(
    dataset_name: str,
    registries: dict[str, dict[str, Any]],
) -> str:
    """Format dataset options with catalog status when needed."""
    dataset = get_registry_entry(registries["datasets"], "datasets", dataset_name)
    display_name = str(dataset.get("display_name") or dataset.get("name") or dataset_name)
    status = str(dataset.get("status") or "")
    if status and status != "implemented":
        return f"{display_name} ({format_catalog_status(status)})"
    return display_name


def non_implemented_dataset_message(
    dataset_name: str,
    registries: dict[str, dict[str, Any]],
) -> str:
    """Return the disabled-run explanation for catalog-only datasets."""
    dataset = get_registry_entry(registries["datasets"], "datasets", dataset_name)
    display_name = str(dataset.get("display_name") or dataset.get("name") or dataset_name)
    backend = str(dataset.get("download_backend") or "not available")
    return (
        f"{display_name} is cataloged as {format_catalog_status(dataset_catalog_status(dataset_name, registries))}. "
        f"The downloader/backend is {backend}, so it cannot be prepared or run yet."
    )


def is_runnable_technique(
    technique_id: str,
    registries: dict[str, dict[str, Any]],
    plugin_options: dict[str, dict[str, Any]],
) -> bool:
    """Return whether a selected technique can be executed by this app."""
    return technique_id in plugin_options or is_implemented_technique(
        technique_id,
        registries,
    )


def is_implemented_benchmark(
    benchmark_id: str,
    registries: dict[str, dict[str, Any]],
) -> bool:
    """Return whether a benchmark protocol can be run by the current evaluator."""
    benchmark = get_registry_entry(registries["benchmarks"], "benchmarks", benchmark_id)
    return str(benchmark.get("status")) == "implemented"


def non_implemented_technique_message(
    technique_id: str,
    registries: dict[str, dict[str, Any]],
) -> str:
    """Return the disabled-run explanation for catalog-only techniques."""
    technique = get_registry_entry(registries["techniques"], "techniques", technique_id)
    display_name = str(technique.get("display_name") or technique_id)
    status = str(technique.get("status") or "coming_soon")
    if status == "plugin_required":
        return (
            f"{display_name} is cataloged as plugin required. Upload a custom "
            "technique plugin to run this workflow."
        )
    return (
        f"{display_name} is cataloged as {format_catalog_status(status)} and is "
        "not implemented in the built-in runner yet."
    )


def non_implemented_benchmark_message(
    benchmark_ids: list[str],
    registries: dict[str, dict[str, Any]],
) -> str:
    """Return the disabled-run explanation for catalog-only benchmarks."""
    names = []
    statuses = []
    for benchmark_id in benchmark_ids:
        benchmark = get_registry_entry(registries["benchmarks"], "benchmarks", benchmark_id)
        names.append(str(benchmark.get("display_name") or benchmark_id))
        statuses.append(
            format_catalog_status(str(benchmark.get("status") or "coming_soon"))
        )
    status_label = ", ".join(dict.fromkeys(statuses))
    return (
        "Selected benchmark protocol(s) are not implemented yet: "
        + ", ".join(names)
        + f". Status: {status_label}. The current evaluator does not compute all "
        "required files, fields, or metrics for these protocols."
    )


def format_catalog_status(status: str) -> str:
    """Format registry status labels for UI text."""
    return status.replace("_", " ")


def format_required_fields(fields: Any) -> str:
    """Format nested required field mappings for catalog tables."""
    if not isinstance(fields, dict):
        return ""
    parts = []
    for filename, values in fields.items():
        if isinstance(values, list):
            parts.append(f"{filename}: {', '.join(str(value) for value in values)}")
    return " | ".join(parts)


def format_metric_references(
    metric_ids: list[str],
    registries: dict[str, dict[str, Any]],
) -> str:
    """Format benchmark metric IDs using registry display names and statuses."""
    metrics = metric_by_id(registries.get("metrics", {}))
    labels = []
    for metric_id in metric_ids:
        metric = metrics.get(metric_id)
        if not metric:
            labels.append(metric_id)
            continue
        label = str(metric.get("display_name") or metric_id)
        status = str(metric.get("status") or "")
        if status and status != "implemented":
            label = f"{label} ({format_catalog_status(status)})"
        labels.append(label)
    return ", ".join(labels)


def technique_library_rows(registries: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    """Build table rows for the technique library."""
    rows = []
    for technique in registries["techniques"].get("techniques", []):
        if not isinstance(technique, dict):
            continue
        rows.append(
            {
                "Technique ID": str(technique.get("technique_id") or technique.get("name") or ""),
                "Display Name": str(technique.get("display_name") or technique.get("name") or ""),
                "Category": str(technique.get("category") or ""),
                "Status": format_catalog_status(str(technique.get("status") or "")),
                "Runtime": str(technique.get("estimated_runtime") or ""),
                "Requires": ", ".join(list_field(technique, "requires")),
                "Optional Components": ", ".join(list_field(technique, "optional_components")),
                "Recommended Datasets": ", ".join(list_field(technique, "recommended_datasets")),
                "Recommended Benchmarks": ", ".join(list_field(technique, "recommended_benchmarks")),
                "Compatible Tasks": ", ".join(list_field(technique, "compatible_task_types")),
                "Implementation": str(technique.get("implementation_module") or ""),
                "Description": str(technique.get("description") or ""),
                "Notes": str(technique.get("notes") or ""),
            }
        )
    return rows


def benchmark_library_rows(registries: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    """Build table rows for the benchmark library."""
    rows = []
    for benchmark in registries["benchmarks"].get("benchmarks", []):
        if not isinstance(benchmark, dict):
            continue
        rows.append(
            {
                "Benchmark ID": str(benchmark.get("benchmark_id") or benchmark.get("name") or ""),
                "Display Name": str(benchmark.get("display_name") or benchmark.get("name") or ""),
                "Category": str(benchmark.get("category") or ""),
                "Status": format_catalog_status(str(benchmark.get("status") or "")),
                "Required Files": ", ".join(list_field(benchmark, "required_files")),
                "Required Fields": format_required_fields(benchmark.get("required_fields")),
                "Compatible Tasks": ", ".join(list_field(benchmark, "compatible_task_types")),
                "Recommended Datasets": ", ".join(list_field(benchmark, "recommended_datasets")),
                "Recommended Techniques": ", ".join(list_field(benchmark, "recommended_techniques")),
                "Metrics": format_metric_references(
                    list_field(benchmark, "metrics"),
                    registries,
                ),
                "Description": str(benchmark.get("description") or ""),
                "Notes": str(benchmark.get("notes") or ""),
            }
        )
    return rows


def plugin_compatibility_warnings(
    dataset_name: str,
    plugin: dict[str, Any] | None,
    registries: dict[str, dict[str, Any]],
) -> list[str]:
    """Return task-type warnings for a selected plugin."""
    if not plugin:
        return []
    dataset = get_registry_entry(registries["datasets"], "datasets", dataset_name)
    task_type = str(dataset.get("task_type", ""))
    compatible_task_types = list_field(plugin["manifest"], "compatible_task_types")
    if task_type and compatible_task_types and task_type not in compatible_task_types:
        return [
            (
                f"{plugin['manifest']['name']} does not list task type "
                f"'{task_type}' as compatible."
            )
        ]
    return []


def status_rows(
    project_root: Path,
    dataset_statuses: dict[str, dict[str, Any]],
    registries: dict[str, dict[str, Any]],
    profile_mode: str = "mini",
) -> list[dict[str, str]]:
    """Build dataset status table rows."""
    rows = []
    for dataset in dataset_statuses.values():
        status = dataset["status"]
        registry_entry = get_registry_entry(
            registries["datasets"],
            "datasets",
            str(dataset["name"]),
        )
        summary = build_dataset_preparation_summary(project_root, str(dataset["id"]), profile_mode)
        profile = selected_status_profile(status, profile_mode)
        validity = profile.get("dataset_validity") if isinstance(profile.get("dataset_validity"), dict) else {}
        rows.append(
            {
                "Dataset": str(dataset["name"]),
                "Dataset ID": display_dataset_id(summary["dataset_id"]),
                "Prepared Mode": summary["prepared_mode"],
                "Corpus Type": str(validity.get("corpus_type") or ""),
                "Evaluation Split": str(validity.get("evaluation_split") or ""),
                "Leakage Status": str(validity.get("leakage_status") or ""),
                "Publication Valid": badge(bool(validity.get("publication_valid"))),
                "Corpus Rows": summary["corpus_rows"],
                "Query Rows": summary["query_rows"],
                "Qrels Rows": summary["qrels_rows"],
                "Chunk Count": summary["chunk_count"],
                "Chunk Profile": summary["chunk_profile"],
                "BM25 Profile": summary["bm25_profile"],
                "FAISS Profile": summary["faiss_profile"],
                "Last Prepared": summary["last_prepared"],
                "Catalog Status": format_catalog_status(
                    str(registry_entry.get("status") or "")
                ),
                "Domain": str(registry_entry.get("domain") or ""),
                "Task Type": str(registry_entry.get("task_type") or ""),
                "Backend": str(registry_entry.get("download_backend") or ""),
                "Downloaded": badge(bool(profile.get("processed_ready"))),
                "Processed": badge(bool(profile.get("processed_ready"))),
                "Chunks": badge(any_ready(profile.get("chunks"))),
                "BM25": badge(any_ready(profile.get("bm25"))),
                "FAISS": badge(any_ready(profile.get("faiss"))),
            }
        )
    return rows


def display_dataset_id(dataset_id: Any) -> str:
    """Return a user-facing dataset id without legacy adapter suffixes."""
    text = str(dataset_id)
    for suffix in ("_mini", "_demo"):
        if text.endswith(suffix):
            return text[: -len(suffix)]
    return text


def selected_status_profile(status: dict[str, Any], mode: str) -> dict[str, Any]:
    profiles = status.get("profiles")
    if isinstance(profiles, dict) and isinstance(profiles.get(mode), dict):
        return profiles[mode]
    return {}


def any_ready(value: Any) -> bool:
    return isinstance(value, dict) and any(
        isinstance(item, dict) and bool(item.get("ready"))
        for item in value.values()
    )


def badge(is_ready: bool, optional: bool = False) -> str:
    """Return a compact status badge string."""
    if optional:
        return "Not required"
    return "Ready" if is_ready else "Missing"


def render_prepare_button(
    dataset_id: str,
    dataset_name: str,
    default_size: int | None,
    prepare_func: Callable[..., dict[str, Any]],
    project_root: Path,
    dataset_statuses: dict[str, dict[str, Any]],
) -> None:
    """Render one dataset profile prepare row."""
    cols = st.columns([2, 1])
    profile = cols[0].selectbox(
        f"{dataset_name} profile",
        list(DATASET_PROFILE_OPTIONS),
        format_func=format_dataset_profile,
        index=dataset_profile_index(default_size),
        key=f"prepare_{dataset_name}",
    )
    if cols[1].button(f"Prepare {dataset_name}"):
        sample_size = DATASET_PROFILE_SAMPLE_SIZES[profile]
        try:
            result = prepare_func(project_root / "datasets", sample_size=sample_size, mode=profile)
        except DatasetPreparationError as exc:
            st.error(str(exc))
        else:
            state = "prepared" if result["created"] else "already exists"
            mode = profile
            update_dataset_status(
                project_root / "datasets",
                dataset_id,
                mode=mode,
                downloaded=True,
                processed=True,
                sample_size=int(result.get("sample_size") or sample_size or 0) or None,
                corpus_rows=int(result.get("corpus_rows") or result.get("sample_size") or sample_size or 0) or None,
                query_rows=int(result.get("query_rows") or result.get("sample_size") or sample_size or 0) or None,
                qrels_rows=int(result.get("qrels_rows") or result.get("sample_size") or sample_size or 0) or None,
            )
            st.success(f"{dataset_name} {state} with {result['sample_size']} examples.")
            reload_statuses(project_root, dataset_statuses)


def has_preparable_missing_assets(readiness: dict[str, Any]) -> bool:
    """Return whether one-click preparation can address missing asset checks."""
    preparable_checks = {
        "Dataset prepared",
        "queries.jsonl",
        "corpus.jsonl",
        "qrels.tsv",
        "Chunks",
        "BM25 index",
        "FAISS index",
        "Retriever index",
        "Rerank candidates",
        "HyDE retriever",
        "Compression retriever",
        "Iterative retriever",
        "Decomposition retriever",
        "Corrective retriever",
        "Verifier retriever",
        "Self-RAG retriever",
        "Confidence retriever",
        "Text graph index",
        "Text GraphRAG assets",
        "RAPTOR hierarchy",
        "Agentic RAG assets",
    }
    return any(
        item["status"] == "missing" and item["name"] in preparable_checks
        for item in readiness["checks"]
    )


def prepare_missing_assets_for_run(
    project_root: Path,
    config: ExperimentConfig,
    readiness: dict[str, Any],
) -> dict[str, Any]:
    """Prepare only the dataset, chunks, and indexes missing for a run config."""
    steps = preparation_steps(config, readiness)
    if not steps:
        st.info("No dataset, chunk, or index assets need preparation.")
        return check_experiment_readiness(project_root, config)

    progress_bar = st.progress(0.0)
    progress_text = st.empty()
    log = st.empty()
    messages: list[str] = []
    total = len(steps)

    for index, step in enumerate(steps, start=1):
        progress_text.write(f"{step}...")
        message = run_preparation_step(project_root, config, step)
        messages.append(message)
        log.write("\n".join(messages))
        progress_bar.progress(index / total)

    progress_text.write("Re-checking readiness...")
    return check_experiment_readiness(project_root, config)


def preparation_steps(
    config: ExperimentConfig,
    readiness: dict[str, Any],
) -> list[str]:
    """Return ordered missing asset steps for the selected run."""
    missing_names = {
        item["name"]
        for item in readiness["checks"]
        if item["status"] == "missing"
    }
    requirements = readiness.get("requirements", {})
    paths = readiness.get("paths", {})
    steps: list[str] = []

    if missing_names & {"Dataset prepared", "queries.jsonl", "corpus.jsonl", "qrels.tsv"}:
        steps.append("Prepare dataset")

    if "Chunks" in missing_names or (
        needs_any_index_for_selection(config, missing_names)
        and not Path(paths["chunk"]).exists()
    ):
        steps.append("Create chunks")

    if should_prepare_bm25(config, requirements, missing_names, paths):
        steps.append("Build BM25 index")
    if should_prepare_faiss(config, requirements, missing_names, paths):
        steps.append("Build FAISS index")
    if should_prepare_text_graph(config, missing_names, paths):
        steps.append("Build Text graph index")
    if should_prepare_raptor_hierarchy(config, missing_names, paths):
        steps.append("Build RAPTOR hierarchy")

    return steps


def should_prepare_bm25(
    config: ExperimentConfig,
    requirements: dict[str, Any],
    missing_names: set[str],
    paths: dict[str, Path],
) -> bool:
    """Return whether BM25 is the missing required index for this run."""
    if Path(paths["bm25"]).exists():
        return False
    if bool(requirements.get("bm25_index", False)):
        return "BM25 index" in missing_names
    if config.technique_id == "Rerank-RAG":
        return config.retriever_type in {"bm25", "hybrid"} and "Rerank candidates" in missing_names
    if config.technique_id == "HyDE-RAG":
        return config.retriever_type in {"bm25", "hybrid"} and "HyDE retriever" in missing_names
    if config.technique_id in {"Compression RAG", "compression_rag"}:
        return config.retriever_type in {"bm25", "hybrid"} and "Compression retriever" in missing_names
    if config.technique_id in {"Iterative RAG", "iterative_rag"}:
        return config.retriever_type in {"bm25", "hybrid"} and "Iterative retriever" in missing_names
    if config.technique_id in {"Decomposition RAG", "decomposition_rag"}:
        return config.retriever_type in {"bm25", "hybrid"} and "Decomposition retriever" in missing_names
    if config.technique_id in {"Corrective RAG", "corrective_rag", "corrective-rag"}:
        return (
            config.retriever_type in {"bm25", "hybrid"}
            or config.correction_mode == "fallback_hybrid"
        ) and "Corrective retriever" in missing_names
    if config.technique_id in {"Verifier-guided RAG", "verifier_rag", "verifier-rag"}:
        return config.retriever_type in {"bm25", "hybrid", "rerank"} and "Verifier retriever" in missing_names
    if config.technique_id in {"Self-RAG Style", "self_rag", "self-rag"}:
        return config.retriever_type in {"bm25", "hybrid", "rerank"} and "Self-RAG retriever" in missing_names
    if config.technique_id in {"Confidence-aware RAG", "confidence_rag", "confidence-rag"}:
        return config.retriever_type in {"bm25", "hybrid", "rerank"} and "Confidence retriever" in missing_names
    if config.technique_id in {"Prompt-injection-resistant RAG", "injection_resistant_rag", "injection-resistant-rag"}:
        return config.retriever_type in {"bm25", "hybrid", "rerank"} and "Injection-resistant retriever" in missing_names
    if config.technique_id in {"Poisoning-aware Source-trust RAG", "source_trust_rag", "source-trust-rag"}:
        return config.retriever_type in {"bm25", "hybrid", "rerank"} and "Source-trust retriever" in missing_names
    if config.technique_id in {"Access-controlled Privacy-aware RAG", "access_controlled_rag", "access-controlled-rag"}:
        return config.retriever_type in {"bm25", "hybrid", "rerank"} and "Access-controlled retriever" in missing_names
    if config.technique_id in {"Agentic Text-only RAG", "agentic_rag", "agentic-rag"}:
        return (
            config.default_retrieval_backend in {"bm25", "hybrid", "rerank"}
            and "Agentic RAG assets" in missing_names
        )
    if config.technique_id in {"Text GraphRAG", "text_graphrag", "text-graphrag"}:
        return (
            config.seed_retrieval_backend in {"bm25", "hybrid"}
            and "Text GraphRAG assets" in missing_names
        )
    if "Retriever index" in missing_names:
        return config.retriever_type in {"bm25", "hybrid"}
    return False


def should_prepare_faiss(
    config: ExperimentConfig,
    requirements: dict[str, Any],
    missing_names: set[str],
    paths: dict[str, Path],
) -> bool:
    """Return whether FAISS is the missing required index for this run."""
    faiss_exists = Path(paths["faiss_index"]).exists() and Path(paths["faiss_metadata"]).exists()
    if faiss_exists:
        return False
    if bool(requirements.get("faiss_index", False)):
        return "FAISS index" in missing_names
    if config.technique_id == "Rerank-RAG":
        return config.retriever_type in {"dense", "hybrid"} and "Rerank candidates" in missing_names
    if config.technique_id == "HyDE-RAG":
        return config.retriever_type in {"dense", "hybrid"} and "HyDE retriever" in missing_names
    if config.technique_id in {"Compression RAG", "compression_rag"}:
        return config.retriever_type in {"dense", "hybrid"} and "Compression retriever" in missing_names
    if config.technique_id in {"Iterative RAG", "iterative_rag"}:
        return config.retriever_type in {"dense", "hybrid"} and "Iterative retriever" in missing_names
    if config.technique_id in {"Decomposition RAG", "decomposition_rag"}:
        return config.retriever_type in {"dense", "hybrid"} and "Decomposition retriever" in missing_names
    if config.technique_id in {"Corrective RAG", "corrective_rag", "corrective-rag"}:
        return (
            config.retriever_type in {"dense", "hybrid"}
            or config.correction_mode == "fallback_hybrid"
        ) and "Corrective retriever" in missing_names
    if config.technique_id in {"Verifier-guided RAG", "verifier_rag", "verifier-rag"}:
        return config.retriever_type in {"dense", "hybrid"} and "Verifier retriever" in missing_names
    if config.technique_id in {"Self-RAG Style", "self_rag", "self-rag"}:
        return config.retriever_type in {"dense", "hybrid"} and "Self-RAG retriever" in missing_names
    if config.technique_id in {"Confidence-aware RAG", "confidence_rag", "confidence-rag"}:
        return config.retriever_type in {"dense", "hybrid"} and "Confidence retriever" in missing_names
    if config.technique_id in {"Prompt-injection-resistant RAG", "injection_resistant_rag", "injection-resistant-rag"}:
        return config.retriever_type in {"dense", "hybrid"} and "Injection-resistant retriever" in missing_names
    if config.technique_id in {"Poisoning-aware Source-trust RAG", "source_trust_rag", "source-trust-rag"}:
        return config.retriever_type in {"dense", "hybrid"} and "Source-trust retriever" in missing_names
    if config.technique_id in {"Access-controlled Privacy-aware RAG", "access_controlled_rag", "access-controlled-rag"}:
        return config.retriever_type in {"dense", "hybrid"} and "Access-controlled retriever" in missing_names
    if config.technique_id in {"Agentic Text-only RAG", "agentic_rag", "agentic-rag"}:
        return (
            config.default_retrieval_backend in {"dense", "hybrid"}
            and "Agentic RAG assets" in missing_names
        )
    if config.technique_id in {"Text GraphRAG", "text_graphrag", "text-graphrag"}:
        return (
            config.seed_retrieval_backend in {"dense", "hybrid"}
            and "Text GraphRAG assets" in missing_names
        )
    if "Retriever index" in missing_names:
        return config.retriever_type in {"dense", "hybrid"}
    return False


def needs_any_index_for_selection(config: ExperimentConfig, missing_names: set[str]) -> bool:
    """Return whether a selected retriever backend is missing an index."""
    if "Retriever index" in missing_names:
        return config.retriever_type in {"bm25", "dense", "hybrid"}
    return bool(
        missing_names
        & {
            "BM25 index",
            "FAISS index",
            "Rerank candidates",
            "HyDE retriever",
            "Compression retriever",
            "Iterative retriever",
            "Decomposition retriever",
            "Corrective retriever",
            "Verifier retriever",
            "Self-RAG retriever",
            "Confidence retriever",
            "Text graph index",
            "Text GraphRAG assets",
            "RAPTOR hierarchy",
            "Agentic RAG assets",
        }
    )


def should_prepare_text_graph(
    config: ExperimentConfig,
    missing_names: set[str],
    paths: dict[str, Path],
) -> bool:
    """Return whether the Text GraphRAG graph index is missing."""
    if config.technique_id not in {"Text GraphRAG", "text_graphrag", "text-graphrag"}:
        return False
    if Path(paths["graph"]).exists():
        return False
    return bool(missing_names & {"Text graph index", "Text GraphRAG assets"})


def should_prepare_raptor_hierarchy(
    config: ExperimentConfig,
    missing_names: set[str],
    paths: dict[str, Path],
) -> bool:
    """Return whether the RAPTOR hierarchy asset is missing."""
    if config.technique_id not in {
        "RAPTOR-style Hierarchical RAG",
        "raptor_rag",
        "raptor-rag",
    }:
        return False
    if Path(paths["raptor_hierarchy"]).exists():
        return False
    return "RAPTOR hierarchy" in missing_names


def run_preparation_step(
    project_root: Path,
    config: ExperimentConfig,
    step: str,
) -> str:
    """Run one preparation step and return a compact progress message."""
    profile_mode = str(getattr(config, "dataset_mode", "") or "mini")
    if step == "Prepare dataset":
        return prepare_dataset_for_run(project_root, config.dataset_id, profile_mode)
    if step == "Create chunks":
        result = create_chunks(
            corpus_path=get_dataset_paths(project_root, config.dataset_id, profile_mode)["corpus"],
            chunks_dir=project_root / "chunks",
            datasets_dir=project_root / "datasets",
            dataset_id=config.dataset_id,
            chunk_size=config.chunk_size,
            overlap=config.overlap,
            mode=profile_mode,
        )
        verb = "Created" if result["created"] else "Reused"
        return f"{verb} chunks: {result['chunk_count']}"
    if step == "Build BM25 index":
        result = build_or_load_bm25_index(
            chunk_path=get_chunk_path(
                project_root / "chunks",
                config.dataset_id,
                config.chunk_size,
                config.overlap,
                profile_mode,
            ),
            indexes_dir=project_root / "indexes",
            datasets_dir=project_root / "datasets",
            dataset_id=config.dataset_id,
            mode=profile_mode,
        )
        verb = "Built" if result["created"] else "Reused"
        return f"{verb} BM25 index: {result['chunk_count']} chunks"
    if step == "Build FAISS index":
        result = build_or_load_faiss_index(
            chunk_path=get_chunk_path(
                project_root / "chunks",
                config.dataset_id,
                config.chunk_size,
                config.overlap,
                profile_mode,
            ),
            indexes_dir=project_root / "indexes",
            datasets_dir=project_root / "datasets",
            dataset_id=config.dataset_id,
            model_name=config.embedding_model,
            mode=profile_mode,
        )
        verb = "Built" if result["created"] else "Reused"
        return f"{verb} FAISS index: {result['chunk_count']} chunks"
    if step == "Build Text graph index":
        result = build_text_graph(
            dataset_id=config.dataset_id,
            chunk_size=config.chunk_size,
            overlap=config.overlap,
            max_terms_per_chunk=config.max_terms_per_chunk,
            max_chunk_edges=config.max_chunk_edges,
            project_root=project_root,
            mode=profile_mode,
        )
        return f"Built Text graph: {result['node_count']} nodes, {result['edge_count']} edges"
    if step == "Build RAPTOR hierarchy":
        result = build_raptor_hierarchy(
            dataset_id=config.dataset_id,
            chunk_size=config.chunk_size,
            overlap=config.overlap,
            grouping_mode=config.grouping_mode,
            summary_mode=config.summary_mode,
            group_size=config.group_size,
            max_levels=config.max_levels,
            project_root=project_root,
            mode=profile_mode,
        )
        return (
            f"Built RAPTOR hierarchy: {result['node_count']} nodes, "
            f"{result['edge_count']} edges, {result['hierarchy_levels']} levels"
        )
    raise ValueError(f"Unknown preparation step: {step}")


def prepare_dataset_for_run(project_root: Path, dataset_id: str, mode: str = "mini") -> str:
    """Prepare or mark ready the selected built-in dataset adapter."""
    datasets_dir = project_root / "datasets"
    processed_paths = get_dataset_paths(project_root, dataset_id, mode)
    if all(path.exists() for path in processed_paths.values()):
        update_dataset_status(datasets_dir, dataset_id, mode=mode, downloaded=True, processed=True)
        return f"Reused prepared dataset: {dataset_id} ({mode})"

    if dataset_id == "toyrag_demo":
        prepare_toyrag_demo(datasets_dir, mode=mode)
        return f"Prepared ToyRAG-Demo ({mode})"

    if dataset_id not in PREPARABLE_DATASETS:
        raise DatasetPreparationError(
            f"Dataset '{dataset_id}' cannot be prepared automatically."
        )

    sample_size, prepare_func = PREPARABLE_DATASETS[dataset_id]
    result = prepare_func(datasets_dir, sample_size=sample_size, mode=mode)
    verb = "Prepared" if result["created"] else "Reused"
    return f"{verb} {dataset_id} ({mode}): {result['sample_size']} examples"


def format_dataset_profile(profile: str) -> str:
    """Format dataset profile dropdown labels."""
    labels = {
        "mini": "mini",
        "small": "small",
        "full": "full",
        "demo": "demo",
    }
    return labels.get(profile, profile)


def active_dataset_profile(dataset_statuses: dict[str, dict[str, Any]], dataset_id: str) -> str:
    """Return the selected dataset's active profile, falling back to mini."""
    status = dataset_statuses.get(dataset_id) or {}
    active_profile = str(status.get("active_profile") or "mini")
    return active_profile if active_profile in DATASET_PROFILE_OPTIONS else "mini"


def count_available_questions(project_root: Path, dataset_id: str, mode: str = "mini") -> int:
    """Return the number of prepared questions for a dataset, or 0 if unavailable."""
    queries_path = get_dataset_paths(project_root, dataset_id, mode)["queries"]
    if queries_path.exists():
        with queries_path.open("r", encoding="utf-8") as file:
            return sum(1 for line in file if line.strip())
    try:
        status = load_dataset_status(project_root / "datasets", dataset_id)
    except Exception:
        return 0
    query_rows = get_profile_status(status, mode).get("query_rows")
    return int(query_rows or 0)


def run_control_dir(project_root: Path) -> Path:
    """Return the directory used for lightweight run control flags."""
    return project_root / "runs" / ".control"


def run_control_path(project_root: Path, action: str) -> Path:
    """Return a run-control flag path."""
    return run_control_dir(project_root) / action


def set_run_control(project_root: Path, action: str) -> None:
    """Set a run-control flag."""
    directory = run_control_dir(project_root)
    directory.mkdir(parents=True, exist_ok=True)
    run_control_path(project_root, action).write_text(action, encoding="utf-8")


def clear_run_control(project_root: Path, action: str | None = None) -> None:
    """Clear one or all run-control flags."""
    actions = [action] if action else ["pause", "stop"]
    for current_action in actions:
        path = run_control_path(project_root, current_action)
        if path.exists():
            path.unlink()


def render_run_control_buttons(project_root: Path) -> None:
    """Render pause and stop controls for long-running experiments."""
    cols = st.columns(2)
    if cols[0].button("Pause current experiment"):
        set_run_control(project_root, "pause")
        st.info("Pause requested. The experiment will pause after the current question.")
    if cols[1].button("Stop current experiment"):
        set_run_control(project_root, "stop")
        clear_run_control(project_root, "pause")
        st.warning("Stop requested. The experiment will stop after the current question and preserve partial outputs.")
    st.caption(
        "Pause and stop are checked after each committed question. Paused experiments "
        "can be resumed later from the persistent Resume experiment section."
    )


def run_control_decision(project_root: Path) -> str:
    """Return a durable control decision after the current query is committed."""
    if run_control_path(project_root, "stop").exists():
        clear_run_control(project_root, "stop")
        return "stop"
    if run_control_path(project_root, "pause").exists():
        clear_run_control(project_root, "pause")
        return "pause"
    return ""


def render_resume_experiment_section(project_root: Path) -> None:
    """Render selectable durable resume controls."""
    runs = discover_resumable_runs(project_root)
    batches = discover_resumable_batches(project_root)
    choices = [*batches, *runs]
    with st.expander("Resume experiment", expanded=bool(choices)):
        if not choices:
            st.caption("No resumable experiment checkpoints were found.")
            return
        labels = [str(choice["label"]) for choice in choices]
        selected_label = st.selectbox("Resumable run or batch", labels, key="resume_checkpoint_select")
        selected = choices[labels.index(selected_label)]
        st.json(resume_details_payload(selected), expanded=False)
        cols = st.columns(2)
        if cols[0].button("Resume selected", key="resume_selected_checkpoint"):
            clear_run_control(project_root)
            progress_bar = st.progress(
                float(selected.get("completed", 0) or 0) / max(1, int(selected.get("total", 1) or 1))
            )
            progress_text = st.empty()

            def update_progress(done: int, total: int) -> None:
                progress_bar.progress(done / max(1, total))
                progress_text.write(f"Completed {done} of {total} questions.")

            try:
                if selected["type"] == "batch":
                    result = resume_batch_checkpoint(
                        project_root,
                        str(selected["batch_id"]),
                        progress_text,
                        update_progress,
                    )
                else:
                    run_dir = Path(selected["run_dir"])
                    selected_provider = canonical_provider_id(
                        (selected.get("checkpoint") or {}).get("generator_mode", "mock")
                    )
                    progress_text.write(
                        f"Resuming {run_dir.name}. Completed {selected.get('completed')} "
                        f"of {selected.get('total')} questions."
                    )
                    result = resume_experiment(
                        project_root,
                        run_dir,
                        api_key=temporary_api_key_for_provider(selected_provider),
                        progress_callback=update_progress,
                        control_callback=lambda: run_control_decision(project_root),
                    )
                st.session_state["last_run"] = result
            except ExperimentPaused as exc:
                st.info(str(exc))
            except ExperimentStopped as exc:
                st.warning(str(exc))
            except (EvaluationError, RetrieverError, GeneratorError, ValueError) as exc:
                st.error(str(exc))
            else:
                progress_bar.progress(1.0)
                st.success("Resume completed.")
        confirm = cols[1].checkbox("Confirm discard checkpoint", key="discard_resume_checkpoint_confirm")
        if cols[1].button("Discard checkpoint", disabled=not confirm, key="discard_resume_checkpoint"):
            discard_resume_checkpoint(project_root, selected)
            st.warning("Checkpoint discarded. Partial run files were not deleted.")


def resume_details_payload(choice: dict[str, Any]) -> dict[str, Any]:
    checkpoint = choice.get("checkpoint") or {}
    if choice.get("type") == "batch":
        return {
            "type": "batch",
            "batch_id": checkpoint.get("batch_id"),
            "batch_name": checkpoint.get("batch_name"),
            "status": checkpoint.get("batch_status"),
            "current_simulation_index": checkpoint.get("current_simulation_index"),
            "completed_simulation_names": checkpoint.get("completed_simulation_names"),
            "updated_at": checkpoint.get("updated_at"),
        }
    return {
        "type": "run",
        "run_id": checkpoint.get("run_id"),
        "dataset": checkpoint.get("dataset_id"),
        "technique": checkpoint.get("technique_id"),
        "status": checkpoint.get("run_status"),
        "completed": checkpoint.get("completed_question_count"),
        "total": checkpoint.get("total_selected_query_count"),
        "next_query_position": checkpoint.get("next_query_position"),
        "updated_at": checkpoint.get("updated_at"),
    }


def discard_resume_checkpoint(project_root: Path, choice: dict[str, Any]) -> None:
    if choice.get("type") == "batch":
        path = project_root / "runs" / "batches" / str(choice.get("batch_id")) / "batch_checkpoint.json"
    else:
        path = Path(choice["run_dir"]) / "checkpoint.json"
    if path.exists():
        path.unlink()


def resume_batch_checkpoint(
    project_root: Path,
    batch_id: str,
    progress_text: Any,
    progress_callback: Callable[[int, int], None],
) -> dict[str, Any]:
    """Resume a persisted simulation batch sequentially."""
    checkpoint = load_batch_checkpoint(project_root, batch_id)
    simulations = checkpoint.get("simulations") or []
    batch_name = str(checkpoint.get("batch_name") or batch_id)
    progress_text.write(f"Resuming batch: {batch_name}")
    last_result: dict[str, Any] = {}
    for index, item in enumerate(simulations):
        if str(item.get("status")) == "completed":
            continue
        config_data = dict(item.get("config") or {})
        config_data["simulation_batch_id"] = batch_id
        config_data["simulation_batch_name"] = batch_name
        config_data["simulation_name"] = str(item.get("name") or config_data.get("simulation_name") or "")
        config = ExperimentConfig(**{key: value for key, value in config_data.items() if key in ExperimentConfig.__dataclass_fields__})
        api_key = temporary_api_key_for_provider(config.generator_mode)
        progress_text.write(
            f"Resuming batch: {batch_name}. Simulation {index + 1} of {len(simulations)}: {config.simulation_name}."
        )
        run_id = str(item.get("run_id") or "")
        update_batch_simulation(project_root, batch_id, index, status="running")
        try:
            if run_id and (project_root / "runs" / run_id / "checkpoint.json").exists():
                completed_dir = project_root / "runs" / run_id
                if load_json(completed_dir / "checkpoint.json").get("run_status") == "completed":
                    update_batch_simulation(project_root, batch_id, index, run_id=run_id, status="completed")
                    last_result = {"run_dir": completed_dir, "metrics": load_json(completed_dir / "metrics.json")}
                    continue
                last_result = resume_experiment(
                    project_root,
                    project_root / "runs" / run_id,
                    api_key=api_key,
                    progress_callback=progress_callback,
                    control_callback=lambda: run_control_decision(project_root),
                )
            else:
                readiness = check_experiment_readiness(project_root, config, api_key=api_key)
                if not readiness["ready"]:
                    raise ValueError(format_missing_readiness(readiness))
                pending_run_dir = project_root / "runs" / run_id if run_id else create_run_dir(project_root / "runs")
                if run_id and (not pending_run_dir.exists() or any(pending_run_dir.iterdir())):
                    raise ValueError("Saved batch run is missing its checkpoint; cannot safely start a replacement run.")
                update_batch_simulation(project_root, batch_id, index, run_id=pending_run_dir.name, status="running")
                last_result = run_experiment(
                    project_root,
                    config,
                    generator_mode=config.generator_mode,
                    api_key=api_key,
                    progress_callback=progress_callback,
                    control_callback=lambda: run_control_decision(project_root),
                    run_dir=pending_run_dir,
                )
            update_batch_simulation(
                project_root,
                batch_id,
                index,
                run_id=Path(str(last_result["run_dir"])).name,
                status="completed",
            )
        except ExperimentPaused as exc:
            update_batch_simulation(project_root, batch_id, index, run_id=Path(exc.run_dir).name, status="paused")
            mark_batch_status(project_root, batch_id, "paused")
            raise
        except ExperimentStopped as exc:
            update_batch_simulation(project_root, batch_id, index, run_id=Path(exc.run_dir).name, status="stopped")
            mark_batch_status(project_root, batch_id, "stopped")
            raise
        except Exception:
            update_batch_simulation(project_root, batch_id, index, status="failed")
            mark_batch_status(project_root, batch_id, "failed")
            raise
    mark_batch_status(project_root, batch_id, "completed")
    return last_result


def render_incomplete_run_delete_controls(
    project_root: Path,
    filtered: pd.DataFrame,
) -> None:
    """Render guarded controls for deleting incomplete run folders."""
    if "run_status" not in filtered.columns or "run_id" not in filtered.columns:
        return
    incomplete_run_ids = [
        str(run_id)
        for run_id in filtered.loc[
            filtered["run_status"].astype(str) == "incomplete",
            "run_id",
        ].tolist()
    ]
    if not incomplete_run_ids:
        st.caption("No incomplete runs are visible under the current filters.")
        return

    with st.expander("Delete incomplete experiments", expanded=False):
        st.warning(
            "This permanently deletes selected incomplete run folders from `runs/`."
        )
        selected = st.multiselect(
            "Incomplete runs to delete",
            incomplete_run_ids,
            key="delete_incomplete_run_ids",
        )
        confirm = st.checkbox(
            "I understand this permanently deletes the selected incomplete run folders.",
            key="confirm_delete_incomplete_runs",
        )
        if st.button(
            "Delete selected incomplete experiments",
            disabled=not selected or not confirm,
            key="delete_incomplete_runs_button",
        ):
            deleted = []
            skipped = []
            runs_dir = project_root / "runs"
            for run_id in selected:
                run_dir = runs_dir / run_id
                if delete_incomplete_run_dir(runs_dir, run_dir):
                    deleted.append(run_id)
                else:
                    skipped.append(run_id)
            st.session_state["comparison_selected_run_ids"] = [
                run_id
                for run_id in st.session_state.get("comparison_selected_run_ids", [])
                if run_id not in deleted
            ]
            if deleted:
                st.success(f"Deleted {len(deleted)} incomplete run(s): {', '.join(deleted)}")
            if skipped:
                st.error(f"Skipped {len(skipped)} run(s): {', '.join(skipped)}")
            st.rerun()


def delete_incomplete_run_dir(runs_dir: Path, run_dir: Path) -> bool:
    """Delete a run directory only when it is safely inside runs/."""
    try:
        resolved_runs_dir = runs_dir.resolve()
        resolved_run_dir = run_dir.resolve()
    except OSError:
        return False
    if resolved_run_dir.parent != resolved_runs_dir:
        return False
    if not resolved_run_dir.name.startswith("run_"):
        return False
    if not resolved_run_dir.is_dir():
        return False
    shutil.rmtree(resolved_run_dir)
    return True


def dataset_profile_index(default_size: int | None) -> int:
    """Return the dropdown index for a default sample size."""
    if default_size is None:
        return list(DATASET_PROFILE_OPTIONS).index("full")
    if default_size <= 20:
        return list(DATASET_PROFILE_OPTIONS).index("demo")
    if default_size <= 100:
        return list(DATASET_PROFILE_OPTIONS).index("mini")
    if default_size <= 500:
        return list(DATASET_PROFILE_OPTIONS).index("small")
    return list(DATASET_PROFILE_OPTIONS).index("full")


def reload_statuses(
    project_root: Path, dataset_statuses: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Reload statuses from current dataset metadata."""
    return load_all_dataset_statuses(
        project_root / "datasets",
        list(dataset_statuses.values()),
    )


def asset_paths(
    project_root: Path,
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    embedding_model: str,
    mode: str | None = None,
) -> dict[str, Path]:
    """Return common dataset, chunk, and index paths."""
    dataset_paths = get_dataset_paths(project_root, dataset_id, mode or "mini")
    chunk_path = get_chunk_path(project_root / "chunks", dataset_id, chunk_size, overlap, mode)
    dense_paths = get_faiss_index_paths(
        project_root / "indexes",
        dataset_id,
        chunk_path,
        embedding_model,
        mode,
    )
    return {
        **dataset_paths,
        "chunk": chunk_path,
        "bm25": get_bm25_index_path(project_root / "indexes", dataset_id, chunk_path, mode),
        "faiss_index": dense_paths["index"],
        "faiss_metadata": dense_paths["metadata"],
        "graph": get_graph_path(dataset_id, chunk_size, overlap, project_root, mode),
        "raptor_hierarchy": get_raptor_hierarchy_path(dataset_id, chunk_size, overlap, project_root, mode),
    }


def ensure_asset_chunks(
    *,
    paths: dict[str, Path],
    project_root: Path,
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    mode: str,
) -> dict[str, Any] | None:
    """Create selected-profile chunks on demand for downstream indexes."""
    if paths["chunk"].exists():
        return None
    return create_chunks(
        corpus_path=paths["corpus"],
        chunks_dir=project_root / "chunks",
        datasets_dir=project_root / "datasets",
        dataset_id=dataset_id,
        chunk_size=chunk_size,
        overlap=overlap,
        mode=mode,
    )


def render_readiness(readiness: dict[str, Any]) -> None:
    """Render readiness checks as compact status badge rows."""
    header = st.columns([1.2, 0.8, 2.3, 2.2])
    header[0].markdown("**Check**")
    header[1].markdown("**Status**")
    header[2].markdown("**Message**")
    header[3].markdown("**Suggested action**")
    for item in readiness["checks"]:
        cols = st.columns([1.2, 0.8, 2.3, 2.2])
        cols[0].write(item["name"])
        cols[1].markdown(format_status_badge(item["status"]))
        cols[2].write(item["message"])
        cols[3].write(item["suggested_action"])


def format_status_badge(status: str) -> str:
    """Return a compact markdown status badge."""
    labels = {
        "ready": "`ready`",
        "missing": "`missing`",
        "optional": "`optional`",
        "not_required": "`not_required`",
    }
    return labels.get(status, f"`{status}`")


def format_missing_readiness(readiness: dict[str, Any]) -> str:
    """Return a clean message for missing required run assets."""
    missing = [
        item["name"]
        for item in readiness["checks"]
        if item["status"] == "missing"
    ]
    if not missing:
        return "Required assets are missing. Open Dataset Manager to prepare them."

    return (
        "Missing required asset(s): "
        + ", ".join(missing)
        + ". Open Dataset Manager to prepare the selected dataset, chunks, and indexes."
    )


def default_retriever_index(settings: dict[str, Any], technique_id: str) -> int:
    """Choose a sensible retriever default for the selected technique."""
    return RETRIEVER_TYPES.index(default_retriever_value(technique_id))


def default_retriever_value(technique_id: str) -> str:
    """Choose a sensible retriever value for the selected technique."""
    if technique_id in {
        "No-RAG",
        "RAPTOR-style Hierarchical RAG",
        "raptor_rag",
        "raptor-rag",
    }:
        return "none"
    if technique_id in {"Agentic Text-only RAG", "agentic_rag", "agentic-rag"}:
        return "bm25"
    if technique_id == "Dense-RAG":
        return "dense"
    if technique_id == "Hybrid-RAG":
        return "hybrid"
    return "bm25"


def metrics_rows(metrics_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Format aggregate metrics and latency for the results preview."""
    rows = []
    for name, value in metrics_payload.get("metrics", {}).items():
        rows.append({"Metric": name, "Value": format_metric_value(value)})

    for result in metrics_payload.get("benchmark_results", []):
        if not isinstance(result, dict):
            continue
        rows.append(
            {
                "Metric": f"benchmark:{result.get('benchmark_id')}",
                "Value": format_metric_value(result.get("message")),
            }
        )

    latency = metrics_payload.get("latency", {})
    rows.append(
        {
            "Metric": "total_latency_seconds",
            "Value": format_metric_value(latency.get("total_seconds")),
        }
    )
    rows.append(
        {
            "Metric": "average_latency_seconds",
            "Value": format_metric_value(latency.get("average_seconds")),
        }
    )
    return rows


def format_metric_value(value: Any) -> str:
    """Format metric values as strings for Streamlit/PyArrow-safe display."""
    if isinstance(value, float):
        return f"{value:.6g}"
    if value is None:
        return ""
    return str(value)


def arrow_safe_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with object columns converted for stable Streamlit display."""
    safe = frame.copy()
    for column in safe.columns:
        if safe[column].dtype == "object":
            safe[column] = safe[column].map(format_metric_value)
    return safe


def rows_to_csv(rows: list[dict[str, Any]]) -> str:
    """Convert dictionaries to CSV for download."""
    if not rows:
        return ""

    fieldnames = sorted({key for row in rows for key in row})
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: stringify_csv_value(row.get(key)) for key in fieldnames})
    return buffer.getvalue()


def stringify_csv_value(value: Any) -> str:
    """Make nested values readable in CSV cells."""
    if isinstance(value, (dict, list)):
        return str(value)
    if value is None:
        return ""
    return str(value)


def render_dataset_preview(project_root: Path, dataset_id: str, mode: str = "mini") -> None:
    """Render small corpus/query previews for one prepared dataset."""
    paths = get_dataset_paths(project_root, dataset_id, mode)
    corpus_rows = load_jsonl(paths["corpus"])
    query_rows = load_jsonl(paths["queries"])
    if not corpus_rows or not query_rows:
        st.info("Prepare this dataset before previewing it.")
        return

    cols = st.columns(2)
    cols[0].write("Corpus")
    cols[0].dataframe(corpus_rows[:10], width="stretch", hide_index=True)
    cols[1].write("Queries")
    cols[1].dataframe(query_rows[:10], width="stretch", hide_index=True)


def delete_file(path: Path) -> bool:
    """Delete a generated file if it exists."""
    if path.exists() and path.is_file():
        path.unlink()
        st.success(f"Deleted {path}.")
        return True

    st.info(f"No file found at {path}.")
    return False


def render_artifact_download(path: Path, label: str, run_id: str) -> None:
    """Render one artifact download button."""
    if not path.exists():
        st.button(label, disabled=True, key=f"missing_{run_id}_{label}")
        st.caption("Missing")
        return
    st.download_button(
        label,
        data=path.read_text(encoding="utf-8"),
        file_name=path.name,
        mime="text/plain",
        key=f"download_{run_id}_{label}",
    )
    st.caption("Ready")
