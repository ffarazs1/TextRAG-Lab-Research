from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from textrag_lab.reporting.paper_export import bootstrap_ci, multi_run_comparison_summary


def make_run(tmpdir: Path, run_id: str, metric: str, values: dict[str, float]) -> dict[str, object]:
    run_dir = tmpdir / run_id
    run_dir.mkdir()
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "per_query": [
                    {"query_id": query_id, metric: value}
                    for query_id, value in values.items()
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "run_id": run_id,
        "dataset_id": "toyrag_demo",
        "dataset_mode": "demo",
        "generator": "mock:mock",
        "generator_mode": "mock",
        "generator_model": "mock",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "reranker_model": "none",
        "chunk_size": 300,
        "overlap": 50,
        "top_k": 5,
        "benchmark_id": "QA Benchmark",
        "computed_benchmarks": "QA Benchmark",
        "benchmark_metrics": metric,
        "evaluated_questions": len(values),
        "corpus_fingerprint": "corpus_fp",
        "queries_fingerprint": "queries_fp",
        "qrels_fingerprint": "qrels_fp",
        metric: sum(values.values()) / len(values),
        "artifacts": {"metrics.json": metrics_path},
    }


class ComparisonStatisticsTests(unittest.TestCase):
    def test_higher_is_better_metric_counts_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            run_a = make_run(tmpdir, "run_a", "token_f1", {"q1": 0.9, "q2": 0.7, "q3": 0.4})
            run_b = make_run(tmpdir, "run_b", "token_f1", {"q1": 0.8, "q2": 0.6, "q3": 0.5})

            summary = multi_run_comparison_summary([run_a, run_b], ["run_a", "run_b"], "token_f1", bootstrap_seed=123)
            pairwise = summary["pairwise"][0]

            self.assertTrue(summary["higher_is_better"])
            self.assertEqual(pairwise["run_a_wins"], 2)
            self.assertEqual(pairwise["run_b_wins"], 1)
            self.assertEqual(pairwise["paired_n"], 3)

    def test_lower_is_better_metric_counts_lower_values_as_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            run_a = make_run(tmpdir, "run_a", "average_latency_seconds", {"q1": 1.0, "q2": 1.4, "q3": 0.8})
            run_b = make_run(tmpdir, "run_b", "average_latency_seconds", {"q1": 1.2, "q2": 1.1, "q3": 1.0})

            summary = multi_run_comparison_summary(
                [run_a, run_b],
                ["run_a", "run_b"],
                "average_latency_seconds",
                bootstrap_seed=123,
            )
            pairwise = summary["pairwise"][0]

            self.assertFalse(summary["higher_is_better"])
            self.assertEqual(pairwise["run_a_wins"], 2)
            self.assertEqual(pairwise["run_b_wins"], 1)
            self.assertGreater(float(pairwise["mean_difference_a_minus_b"]), 0.0)

    def test_seeded_bootstrap_confidence_interval_is_deterministic(self) -> None:
        diffs = [0.25, -0.10, 0.40, 0.05, 0.30]

        first = bootstrap_ci(diffs, iterations=200, seed=77)
        second = bootstrap_ci(diffs, iterations=200, seed=77)
        different_seed = bootstrap_ci(diffs, iterations=200, seed=78)

        self.assertEqual(first, second)
        self.assertNotEqual(first, different_seed)
        self.assertLessEqual(first["low"], first["high"])


if __name__ == "__main__":
    unittest.main()
