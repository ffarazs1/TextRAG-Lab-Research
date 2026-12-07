#!/usr/bin/env python3
"""Export predeclared study comparisons from persisted runs without inference.

The study varies the retrieval technique (including reranking) and evaluates
the common QA metrics. All other built-in compatibility checks remain active.
Strict unprojected compatibility is retained beside every study comparison.
"""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from textrag_lab.core.results import discover_runs
from textrag_lab.reporting.paper_export import comparability_report, statistical_summary, holm_adjust, per_query_metric

STUDY_INTERVENTION_FIELDS = {"reranker_model": "Reranking is a declared retrieval intervention",
    "benchmark_id": "Compare only the named common QA metric",
    "computed_benchmarks": "Compare only the named common QA metric",
    "benchmark_metrics": "Compare only the named common QA metric"}


def export_statistics(runs: list[dict], output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in sorted({r["dataset_id"] for r in runs}):
        group = [r for r in runs if r["dataset_id"] == dataset]
        for metric in ("exact_match", "token_f1", "contains_answer"):
            family = []
            for left, right in itertools.combinations(group, 2):
                strict = comparability_report(left, right)
                projected = [{**r, **{field: "declared-study-intervention" for field in STUDY_INTERVENTION_FIELDS}} for r in (left, right)]
                stats = statistical_summary(projected, [left["run_id"], right["run_id"]], metric, bootstrap_seed=20260806)
                if not per_query_metric(left, metric) or not per_query_metric(right, metric):
                    stats = {"status": "unavailable", "reason": "Named common QA metric missing"}
                row = {"dataset_id": dataset, "metric": metric, "run_a": left["run_id"], "run_b": right["run_id"],
                    "strict_compatibility": strict, "study_statistics": stats,
                    "holm_adjusted_p": None, "multiplicity_family": f"{dataset}:{metric}"}
                family.append(row)
            pvalues = [(i, r["study_statistics"]["wilcoxon"]["pvalue"]) for i, r in enumerate(family)
                if r["study_statistics"].get("status") == "computed" and r["study_statistics"].get("wilcoxon", {}).get("available")]
            for i, p in holm_adjust(pvalues).items():
                family[i]["holm_adjusted_p"] = p
            rows.extend(family)
    result = {"policy": STUDY_INTERVENTION_FIELDS, "bootstrap_seed": 20260806,
        "interpretation": "Paired algorithm comparison; not evidence of stochastic equivalence. Holm families are dataset by QA metric; confidence intervals are unadjusted.", "rows": rows}
    (output / "study-paired-statistics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output / "study-paired-statistics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset_id", "metric", "run_a", "run_b", "status", "paired_count", "mean_difference", "holm_adjusted_p", "strict_issues"])
        writer.writeheader()
        for row in rows:
            stats = row["study_statistics"]
            writer.writerow({**{k: row[k] for k in ("dataset_id", "metric", "run_a", "run_b", "holm_adjusted_p")},
                **{k: stats.get(k) for k in ("status", "paired_count", "mean_difference")}, "strict_issues": ",".join(row["strict_compatibility"]["issues"])})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--run-ids", nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    runs = [r for r in discover_runs(args.runs_dir) if r["run_id"] in args.run_ids]
    if {r["run_id"] for r in runs} != set(args.run_ids):
        raise ValueError("Requested run IDs missing")
    export_statistics(runs, args.output_dir)
