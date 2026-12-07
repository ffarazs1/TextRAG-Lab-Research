from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from textrag_lab.core.experiment import ExperimentConfig
from textrag_lab.core.manifest import PROMPT_TEMPLATE_VERSION
from textrag_lab.core.readiness import check_experiment_readiness
from textrag_lab.core.registry import load_registries
from textrag_lab.ui.pages import parse_simulation_upload


ROOT = Path(__file__).resolve().parents[1]
BATCH_FILES = (
    (ROOT / "configs" / "iet_software_streamlit_pilot_batch.yaml", "iet_pilot", 20),
    (ROOT / "configs" / "iet_software_streamlit_full_batch.yaml", "iet_full", 3000),
)
IMPLEMENTED_BENCHMARKS = {
    "QA Benchmark",
    "Answer accuracy",
    "Context precision",
    "Faithfulness",
    "Latency",
}


class UploadFile:
    def __init__(self, path: Path) -> None:
        self.name = path.name
        self._data = path.read_bytes()

    def getvalue(self) -> bytes:
        return self._data


def base_config() -> ExperimentConfig:
    return ExperimentConfig(
        dataset_id="squad",
        dataset_mode="full",
        technique_id="No-RAG",
        benchmark_id="QA Benchmark",
        benchmark_ids=["QA Benchmark"],
        chunk_size=512,
        overlap=64,
        top_k=5,
        generator_model="llama3.1:8b",
        generator_mode="ollama",
        sample_size=1,
        temperature=0.0,
        max_tokens=256,
    )


@pytest.mark.parametrize(("path", "prefix", "sample_size"), BATCH_FILES)
def test_iet_batches_parse_through_streamlit_upload_parser(
    path: Path,
    prefix: str,
    sample_size: int,
) -> None:
    simulations, errors = parse_simulation_upload(UploadFile(path), base_config(), ROOT)

    assert errors == []
    assert len(simulations) == 10
    names = [item["name"] for item in simulations]
    assert len(names) == len(set(names))
    assert all(name.startswith(prefix) and name.endswith(f"_{sample_size}") for name in names)

    configs = [item["config"] for item in simulations]
    assert {config.dataset_id for config in configs} == {"squad", "hotpotqa"}
    assert {config.dataset_mode for config in configs} == {"full"}
    assert {config.sample_size for config in configs} == {sample_size}
    assert {config.generator_mode for config in configs} == {"ollama"}
    assert {config.generator_model for config in configs} == {"llama3.1:8b"}
    assert {config.temperature for config in configs} == {0.0}
    assert {config.max_tokens for config in configs} == {256}
    assert {config.chunk_size for config in configs} == {512}
    assert {config.overlap for config in configs} == {64}
    assert {config.top_k for config in configs} == {5}
    assert {config.candidate_count for config in configs} == {20}
    assert {config.random_seed for config in configs} == {20260806}
    assert {config.prompt_template_version for config in configs} == {PROMPT_TEMPLATE_VERSION}
    assert {config.embedding_model for config in configs} == {"sentence-transformers/all-MiniLM-L6-v2"}
    assert {config.bm25_weight for config in configs} == {0.5}
    assert {config.dense_weight for config in configs} == {0.5}
    assert all(item["api_key"] is None for item in simulations)

    technique_by_name = {item["name"]: item["config"].technique_id for item in simulations}
    assert set(technique_by_name.values()) == {"No-RAG", "BM25-RAG", "Dense-RAG", "Hybrid-RAG", "Rerank-RAG"}
    for config in configs:
        if config.technique_id == "No-RAG":
            assert config.retriever_type == "none"
            assert config.reranker == "none"
        elif config.technique_id == "BM25-RAG":
            assert config.retriever_type == "bm25"
            assert config.reranker == "none"
        elif config.technique_id == "Dense-RAG":
            assert config.retriever_type == "dense"
            assert config.reranker == "none"
        elif config.technique_id == "Hybrid-RAG":
            assert config.retriever_type == "hybrid"
            assert config.reranker == "none"
        elif config.technique_id == "Rerank-RAG":
            assert config.retriever_type == "hybrid"
            assert config.reranker == "cross-encoder/ms-marco-MiniLM-L-6-v2"


@pytest.mark.parametrize(("path", "_prefix", "_sample_size"), BATCH_FILES)
def test_iet_batches_use_only_recognized_publication_components(
    path: Path,
    _prefix: str,
    _sample_size: int,
) -> None:
    registries = load_registries(ROOT / "registry")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    simulations = payload["simulations"]
    datasets = {entry["dataset_id"] for entry in registries["datasets"]["datasets"]}
    techniques = {
        entry["name"]
        for entry in registries["techniques"]["techniques"]
        if entry.get("status") == "implemented"
    }
    benchmarks = {
        entry["name"]
        for entry in registries["benchmarks"]["benchmarks"]
        if entry.get("status") == "implemented"
    }

    for entry in simulations:
        config: dict[str, Any] = entry["config"]
        assert config["dataset_id"] in datasets
        assert config["dataset_id"] in {"squad", "hotpotqa"}
        assert config["technique_id"] in techniques
        assert set(config["benchmark_ids"]).issubset(benchmarks)
        assert set(config["benchmark_ids"]).issubset(IMPLEMENTED_BENCHMARKS)
        assert "api_key" not in config


@pytest.mark.parametrize(("path", "_prefix", "_sample_size"), BATCH_FILES)
def test_iet_batch_readiness_paths_and_requirements_use_publication_assets(
    path: Path,
    _prefix: str,
    _sample_size: int,
) -> None:
    simulations, errors = parse_simulation_upload(UploadFile(path), base_config(), ROOT)
    assert errors == []

    for item in simulations:
        config = item["config"]
        readiness = check_experiment_readiness(ROOT, config)
        paths = readiness["paths"]
        assert f"chunks/{config.dataset_id}/full/chunk_512_overlap_64.jsonl" in str(paths["chunk"])
        assert f"indexes/{config.dataset_id}/full/bm25_chunk_512_overlap_64.pkl" in str(paths["bm25"])
        assert "all-minilm-l6-v2" in str(paths["faiss_index"])
        if config.technique_id == "No-RAG":
            assert readiness["requirements"]["chunks"] is False
            assert readiness["requirements"]["bm25_index"] is False
            assert readiness["requirements"]["faiss_index"] is False
        if config.technique_id == "Rerank-RAG":
            rerank_candidate_checks = [
                check for check in readiness["checks"] if check["name"] == "Rerank candidates"
            ]
            assert rerank_candidate_checks
