from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from textrag_lab.core.checkpoint import (
    ExperimentPaused,
    ExperimentStopped,
    ResumeCompatibilityError,
    discover_resumable_batches,
    discover_resumable_runs,
    load_run_checkpoint,
    mark_run_status,
)
from textrag_lab.core.experiment import ExperimentConfig
from textrag_lab.core.runner import resume_experiment, run_experiment
from textrag_lab.datasets.toyrag_demo import prepare_toyrag_demo


ROOT = Path(__file__).resolve().parents[1]


class DurableResumeTests(unittest.TestCase):
    def test_changed_persisted_query_order_blocks_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = prepared_project(Path(tmp), sample_size=5)
            run_dir = pause_run(root, make_test_config(sample_size=3))
            checkpoint = load_run_checkpoint(run_dir)
            checkpoint["ordered_selected_query_ids"].reverse()
            (run_dir / "checkpoint.json").write_text(json.dumps(checkpoint))
            with self.assertRaisesRegex(ResumeCompatibilityError, "ordered query IDs"):
                resume_experiment(root, run_dir)

    def test_single_run_pause_survives_and_resumes_without_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = prepared_project(Path(tmp), sample_size=5)
            config = make_test_config(sample_size=4)
            calls = {"count": 0}

            def pause_after_first() -> str:
                calls["count"] += 1
                return "pause" if calls["count"] == 1 else ""

            with self.assertRaises(ExperimentPaused) as paused:
                run_experiment(project_root, config, "mock", control_callback=pause_after_first)

            run_dir = paused.exception.run_dir
            checkpoint = load_run_checkpoint(run_dir)
            self.assertEqual(checkpoint["run_status"], "paused")
            self.assertEqual(checkpoint["completed_question_count"], 1)
            self.assertEqual(checkpoint["next_query_position"], 1)
            self.assertEqual(len(checkpoint["ordered_selected_query_ids"]), 4)

            fresh_choices = discover_resumable_runs(project_root)
            self.assertEqual([choice["run_id"] for choice in fresh_choices], [run_dir.name])

            resumed = resume_experiment(project_root, run_dir)
            resumed_checkpoint = load_run_checkpoint(run_dir)
            self.assertEqual(resumed_checkpoint["run_status"], "completed")
            self.assertTrue(resumed_checkpoint["was_resumed"])
            self.assertEqual(resumed_checkpoint["resume_count"], 1)
            self.assertEqual(resumed["metrics"]["num_questions"], 4)
            self.assertEqual(len(read_jsonl(run_dir / "predictions.jsonl")), 4)
            self.assertEqual(len(read_jsonl(run_dir / "retrieved_contexts.jsonl")), 4)
            self.assertEqual(len(read_jsonl(run_dir / "per_query_metrics.jsonl")), 4)
            self.assertEqual(
                len({row["query_id"] for row in read_jsonl(run_dir / "predictions.jsonl")}),
                4,
            )

    def test_resume_uses_selected_run_not_latest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = prepared_project(Path(tmp), sample_size=5)
            first = pause_run(project_root, make_test_config(sample_size=3))
            second = pause_run(project_root, make_test_config(sample_size=4))

            resume_experiment(project_root, first)

            self.assertEqual(load_run_checkpoint(first)["run_status"], "completed")
            self.assertEqual(load_run_checkpoint(second)["run_status"], "paused")

    def test_resume_repairs_partial_query_rows_without_duplicate_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = prepared_project(Path(tmp), sample_size=5)
            run_dir = pause_run(project_root, make_test_config(sample_size=3))
            checkpoint = load_run_checkpoint(run_dir)
            first_query_id = str(checkpoint["ordered_selected_query_ids"][0])

            (run_dir / "retrieved_contexts.jsonl").write_text("", encoding="utf-8")
            (run_dir / "per_query_metrics.jsonl").write_text("", encoding="utf-8")
            checkpoint["completed_query_ids"] = []
            checkpoint["completed_question_count"] = 0
            checkpoint["next_query_position"] = 0
            (run_dir / "checkpoint.json").write_text(json.dumps(checkpoint), encoding="utf-8")

            resume_experiment(project_root, run_dir)

            self.assertEqual(len(read_jsonl(run_dir / "predictions.jsonl")), 3)
            self.assertEqual(len(read_jsonl(run_dir / "retrieved_contexts.jsonl")), 3)
            self.assertEqual(len(read_jsonl(run_dir / "per_query_metrics.jsonl")), 3)
            self.assertEqual(
                [row["query_id"] for row in read_jsonl(run_dir / "predictions.jsonl")].count(first_query_id),
                1,
            )

    def test_stop_marks_run_stopped_and_preserves_partial_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = prepared_project(Path(tmp), sample_size=5)

            with self.assertRaises(ExperimentStopped) as stopped:
                run_experiment(project_root, make_test_config(sample_size=4), "mock", control_callback=lambda: "stop")

            checkpoint = load_run_checkpoint(stopped.exception.run_dir)
            self.assertEqual(checkpoint["run_status"], "stopped")
            self.assertEqual(checkpoint["completed_question_count"], 1)
            self.assertEqual(len(read_jsonl(stopped.exception.run_dir / "predictions.jsonl")), 1)
            self.assertEqual(discover_resumable_runs(project_root), [])

    def test_stale_running_checkpoint_is_discovered_as_interrupted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = prepared_project(Path(tmp), sample_size=5)
            run_dir = pause_run(project_root, make_test_config(sample_size=3))
            checkpoint = load_run_checkpoint(run_dir)
            checkpoint["run_status"] = "running"
            checkpoint["heartbeat_at"] = "2000-01-01T00:00:00Z"
            (run_dir / "checkpoint.json").write_text(json.dumps(checkpoint), encoding="utf-8")

            choices = discover_resumable_runs(project_root)

            self.assertEqual(choices[0]["status"], "interrupted")
            self.assertEqual(load_run_checkpoint(run_dir)["run_status"], "interrupted")

    def test_changed_corpus_fingerprint_blocks_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = prepared_project(Path(tmp), sample_size=5)
            run_dir = pause_run(project_root, make_test_config(sample_size=3))
            corpus_path = project_root / "datasets" / "toyrag_demo" / "demo" / "processed" / "corpus.jsonl"
            corpus_path.write_text(corpus_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

            with self.assertRaisesRegex(ResumeCompatibilityError, "prepared corpus artifact has changed"):
                resume_experiment(project_root, run_dir)

    def test_batch_checkpoint_choice_survives_paused_current_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = prepared_project(Path(tmp), sample_size=5)
            config = make_test_config(sample_size=2)
            config.simulation_batch_id = "batch_resume_test"
            config.simulation_batch_name = "Batch Resume Test"
            config.simulation_name = "first"

            run_dir = pause_run(project_root, config)
            from textrag_lab.core.checkpoint import create_batch_checkpoint, update_batch_simulation

            create_batch_checkpoint(
                project_root,
                batch_id="batch_resume_test",
                batch_name="Batch Resume Test",
                simulations=[{"name": "first", "config": config}],
            )
            update_batch_simulation(project_root, "batch_resume_test", 0, run_id=run_dir.name, status="paused")

            choices = discover_resumable_batches(project_root)

            self.assertEqual(len(choices), 1)
            self.assertEqual(choices[0]["batch_id"], "batch_resume_test")

    def test_existing_completed_run_without_checkpoint_remains_readable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_root = prepared_project(Path(tmp), sample_size=5)
            result = run_experiment(project_root, make_test_config(sample_size=2), "mock")
            (Path(result["run_dir"]) / "checkpoint.json").unlink()

            from textrag_lab.core.results import discover_runs

            runs = discover_runs(project_root / "runs")
            self.assertEqual(len(runs), 1)
            self.assertIn(runs[0]["run_status"], {"completed", "complete"})


def prepared_project(project_root: Path, sample_size: int) -> Path:
    shutil.copytree(ROOT / "registry", project_root / "registry")
    prepare_toyrag_demo(project_root / "datasets", sample_size=sample_size, mode="demo")
    return project_root


def make_test_config(sample_size: int) -> ExperimentConfig:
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
        sample_size=sample_size,
        temperature=0.0,
        max_tokens=64,
        random_seed=12345,
        prompt_template_version="test_prompt_v1",
    )


def pause_run(project_root: Path, config: ExperimentConfig) -> Path:
    with unittest.TestCase().assertRaises(ExperimentPaused) as paused:
        run_experiment(project_root, config, "mock", control_callback=lambda: "pause")
    return paused.exception.run_dir


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    unittest.main()
