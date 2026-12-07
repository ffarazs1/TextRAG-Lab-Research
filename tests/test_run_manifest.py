from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from textrag_lab.core.experiment import ExperimentConfig
from textrag_lab.core.runner import run_experiment
from textrag_lab.datasets.toyrag_demo import prepare_toyrag_demo


ROOT = Path(__file__).resolve().parents[1]


class RunManifestTests(unittest.TestCase):
    def test_identical_seeded_runs_record_matching_query_selection_and_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = Path(tmp)
            shutil.copytree(ROOT / "registry", project_root / "registry")
            prepare_toyrag_demo(project_root / "datasets", sample_size=5, mode="demo")

            config_a = manifest_test_config()
            config_b = manifest_test_config()
            first = run_experiment(project_root, config_a, "mock")
            second = run_experiment(project_root, config_b, "mock")

            first_manifest = load_manifest(first["manifest_path"])
            second_manifest = load_manifest(second["manifest_path"])

            self.assertEqual(first_manifest["random_seed"], 12345)
            self.assertEqual(second_manifest["random_seed"], 12345)
            self.assertEqual(
                first_manifest["query_selection"]["query_ids"],
                second_manifest["query_selection"]["query_ids"],
            )
            self.assertEqual(
                first_manifest["query_selection"]["query_ids_fingerprint"],
                second_manifest["query_selection"]["query_ids_fingerprint"],
            )
            self.assertEqual(first_manifest["config"]["random_seed"], second_manifest["config"]["random_seed"])
            self.assertEqual(first_manifest["config"]["sample_size"], second_manifest["config"]["sample_size"])
            self.assertEqual(first_manifest["dataset"]["queries_fingerprint"], second_manifest["dataset"]["queries_fingerprint"])


def manifest_test_config() -> ExperimentConfig:
    return ExperimentConfig(
        dataset_id="toyrag_demo",
        dataset_mode="demo",
        technique_id="No-RAG",
        benchmark_id="QA Benchmark",
        benchmark_ids=["QA Benchmark"],
        chunk_size=300,
        overlap=50,
        top_k=5,
        generator_model="mock",
        generator_mode="mock",
        sample_size=3,
        temperature=0.0,
        max_tokens=64,
        random_seed=12345,
        prompt_template_version="test_prompt_v1",
    )


def load_manifest(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
