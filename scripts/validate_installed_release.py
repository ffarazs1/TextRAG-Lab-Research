#!/usr/bin/env python3
"""Exercise the installed package from outside a source checkout."""
import argparse
import json
import shutil
from pathlib import Path

from textrag_lab.core.registry import default_registry_dir, load_registries
from textrag_lab.core.experiment import ExperimentConfig
from textrag_lab.core.runner import run_experiment
from textrag_lab.datasets.toyrag_demo import prepare_toyrag_demo
from textrag_lab.preprocessing.chunker import create_chunks
from textrag_lab.retrieval.bm25_retriever import build_or_load_bm25_index


def validate(workspace: Path) -> dict:
    workspace.mkdir(parents=True, exist_ok=False)
    registry = default_registry_dir()
    load_registries(registry)
    shutil.copytree(registry, workspace / "registry")
    paths = prepare_toyrag_demo(workspace / "datasets", sample_size=2, mode="demo")
    chunk = create_chunks(paths["corpus"], workspace / "chunks", workspace / "datasets", "toyrag_demo", 512, 64, mode="demo")
    build_or_load_bm25_index(chunk["path"], workspace / "indexes", workspace / "datasets", "toyrag_demo", mode="demo")
    config = ExperimentConfig(dataset_id="toyrag_demo", dataset_mode="demo", technique_id="BM25-RAG",
        benchmark_id="QA Benchmark", chunk_size=512, overlap=64, top_k=5, generator_model="mock",
        sample_size=2, temperature=0, max_tokens=64)
    result = run_experiment(workspace, config, "mock")
    assert result["metrics"]["num_questions"] == 2
    assert "token_f1" in result["metrics"]["metrics"]
    import textrag_lab
    return {"status": "PASS", "package_path": textrag_lab.__file__, "registry_path": str(registry),
            "run_id": Path(result["run_dir"]).name, "query_count": 2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(validate(args.workspace)))
