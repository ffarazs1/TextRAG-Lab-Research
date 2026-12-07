#!/usr/bin/env python3
"""Recompute the author-confirmed five-test mixed-metric family per dataset.

Reads saved records only. Does not infer, modify historical runs, or relabel
this retrospective manuscript family as a prospectively registered protocol.
"""
from __future__ import annotations
import argparse
import csv
import importlib.metadata
import json
import math
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from textrag_lab.core.manifest import execution_identity, query_ids_fingerprint
from textrag_lab.core.replay import load_rows, stable_metrics
from textrag_lab.core.results import discover_runs
from textrag_lab.fingerprints import file_fingerprint
from textrag_lab.reporting.paper_export import bootstrap_ci, comparability_report, holm_adjust, paired_rank_biserial, wilcoxon_test


def formatted_p(value: float | None) -> str:
    """Manuscript display; preserve full numeric values/underflow flags in JSON."""
    if value is None:
        return "unavailable"
    return "< 1e-12" if value < 1e-12 else f"{value:.7g}"


def read_saved_run(directory: Path, expected: int) -> dict:
    manifest = json.loads((directory / "run_manifest.json").read_text())
    payload = json.loads((directory / "metrics.json").read_text())
    rows = load_rows(directory / "per_query_metrics.jsonl")
    ids = [r["query_id"] for r in rows]
    selection = manifest["query_selection"]
    if len(ids) != expected or ids != selection["query_ids"] or len(set(ids)) != expected:
        raise ValueError(f"Invalid complete ordered query identity: {directory.name}")
    if query_ids_fingerprint(ids) != selection["query_ids_fingerprint"]:
        raise ValueError(f"Query fingerprint mismatch: {directory.name}")
    if stable_metrics(rows) != stable_metrics(payload.get("per_query")):
        raise ValueError(f"Embedded and sidecar metric records disagree: {directory.name}")
    for name in ("predictions.jsonl", "retrieved_contexts.jsonl"):
        if [r["query_id"] for r in load_rows(directory / name)] != ids:
            raise ValueError(f"Output identity mismatch: {directory.name}/{name}")
    return {"directory": directory, "manifest": manifest, "metrics": payload, "rows": rows, "ids": ids}


def contrast_result(new: dict, baseline: dict, contrast: dict, *, seed: int, resamples: int) -> dict:
    if new["ids"] != baseline["ids"]:
        raise ValueError("Different ordered query identities")
    for field in ("dataset_id", "dataset_mode", "corpus_fingerprint", "queries_fingerprint", "qrels_fingerprint"):
        if not new["manifest"]["dataset"].get(field) or new["manifest"]["dataset"].get(field) != baseline["manifest"]["dataset"].get(field):
            raise ValueError(f"Dataset compatibility mismatch: {field}")
    if new["metrics"].get("content_equivalence_policy") != baseline["metrics"].get("content_equivalence_policy"):
        raise ValueError("Content-equivalence policy mismatch")
    metric = contrast["metric"]
    if metric == "recall_at_k" and any(r["manifest"]["config"]["top_k"] != 5 for r in (new, baseline)):
        raise ValueError("Recall@5 requires top_k=5")
    values = []
    for a, b in zip(new["rows"], baseline["rows"]):
        pair = (a.get(metric), b.get(metric))
        if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in pair):
            raise ValueError(f"Missing/non-finite {metric} for query {a['query_id']}")
        values.append(pair)
    differences = [a - b for a, b in values]
    test = wilcoxon_test(differences)
    if not any(differences):
        test = {"available": True, "pvalue": 1.0, "statistic": 0.0,
                "convention": "All paired differences zero: p=1 by explicit degenerate-data convention"}
    if not test.get("available"):
        raise ValueError(f"Wilcoxon unavailable: {test}")
    return {**contrast, "new_run_id": new["directory"].name, "baseline_run_id": baseline["directory"].name,
        "paired_count": len(values), "query_ids_fingerprint": query_ids_fingerprint(new["ids"]),
        "mean_new_minus_baseline": sum(differences) / len(differences),
        "new_mean": sum(a for a, b in values) / len(values), "baseline_mean": sum(b for a, b in values) / len(values),
        "rank_biserial_new_minus_baseline": paired_rank_biserial(differences),
        "bootstrap_seed": seed, "bootstrap_resamples": resamples,
        "bootstrap_ci_95_new_minus_baseline": bootstrap_ci(differences, iterations=resamples, seed=seed),
        "wilcoxon": test, "raw_p": test["pvalue"], "raw_p_underflow": test["pvalue"] == 0.0,
        "holm_p": None, "status": "COMPUTED"}


def recompute(root: Path, output: Path, protocol_path: Path, selected_run_ids: list[str] | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    protocol = yaml.safe_load(protocol_path.read_text())
    if protocol["family_scope"] != "dataset" or len(protocol["contrasts"]) != 5:
        raise ValueError("Exactly five contrasts per dataset are required")
    if len({c["id"] for c in protocol["contrasts"]}) != 5:
        raise ValueError("Contrast IDs must be unique")
    if selected_run_ids is not None and (len(selected_run_ids) != 10 or len(set(selected_run_ids)) != 10):
        raise ValueError("Explicit selection must contain ten unique run IDs")
    discovered = {r["run_id"]: r for r in discover_runs(root / "runs")}
    saved = {}
    for path in sorted((root / "runs").glob("*/run_manifest.json")):
        if selected_run_ids is not None and path.parent.name not in selected_run_ids:
            continue
        manifest = json.loads(path.read_text())
        config = manifest.get("config", {})
        if config.get("sample_size") == protocol["expected_queries"] and config.get("dataset_mode") == "full":
            key = (config["dataset_id"], config["technique_id"])
            if key in saved:
                raise ValueError(f"Ambiguous historical run selection: {key}")
            saved[key] = read_saved_run(path.parent, protocol["expected_queries"])
    if selected_run_ids is not None and {s["directory"].name for s in saved.values()} != set(selected_run_ids):
        raise ValueError("Explicit selection contains missing or ineligible runs")
    families = []
    for dataset in protocol["datasets"]:
        rows, errors = [], []
        for contrast in protocol["contrasts"]:
            try:
                new, old = saved[dataset, contrast["new_system"]], saved[dataset, contrast["baseline"]]
                row = contrast_result(new, old, contrast, seed=protocol["bootstrap_seed"], resamples=protocol["bootstrap_resamples"])
                row["strict_compatibility"] = comparability_report(discovered[new["directory"].name], discovered[old["directory"].name])
                row["interpretation"] = "Retrospective numerical recomputation from saved data; strict historical provenance issues retained"
            except (KeyError, ValueError) as exc:
                row = {**contrast, "status": "UNAVAILABLE", "reason": str(exc), "holm_p": None}
                errors.append(f"{contrast['id']}: {exc}")
            rows.append(row)
        # Never reduce the planned family when a contrast is unavailable.
        if not errors:
            adjusted = holm_adjust([(i, row["raw_p"]) for i, row in enumerate(rows)])
            for i, value in adjusted.items():
                rows[i]["holm_p"] = value
        families.append({"dataset": dataset, "planned_family_size": 5, "status": "COMPUTED" if not errors else "INCOMPLETE", "errors": errors, "contrasts": rows})
    identities = {s["directory"].name: {"run_manifest.json": file_fingerprint(s["directory"] / "run_manifest.json"),
                    "metrics.json": file_fingerprint(s["directory"] / "metrics.json")} for s in saved.values()}
    inputs = output / "inputs"
    inputs.mkdir()
    for saved_run in saved.values():
        score_rows = [{k: row[k] for k in ("query_id", "token_f1", "recall_at_k")} for row in saved_run["rows"]]
        (inputs / (saved_run["directory"].name + ".jsonl")).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in score_rows))
    result = {"protocol": protocol, "protocol_sha256": file_fingerprint(protocol_path), "execution": execution_identity(),
        "scipy_version": importlib.metadata.version("scipy"), "input_checksums": identities, "families": families,
        "claims": {"prospective_registration_established": False, "historical_endpoint": "UNKNOWN", "new_model_inference": False},
        "bootstrap_method": "Paired differences; Python random.Random seeded per contrast; existing percentile order-statistic convention; intervals unadjusted"}
    (output / "five-comparison-statistics.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    columns = ["dataset", "id", "new_system", "baseline", "metric", "status", "paired_count", "mean_new_minus_baseline", "bootstrap_ci_95_low", "bootstrap_ci_95_high", "bootstrap_resamples", "bootstrap_seed", "rank_biserial_new_minus_baseline", "raw_p", "raw_p_underflow", "holm_p", "holm_p_display"]
    with (output / "five-comparison-statistics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore"); writer.writeheader()
        for family in families:
            for row in family["contrasts"]:
                ci = row.get("bootstrap_ci_95_new_minus_baseline") or {}
                writer.writerow({"dataset": family["dataset"], **row, "bootstrap_ci_95_low": ci.get("low"), "bootstrap_ci_95_high": ci.get("high"), "holm_p_display": formatted_p(row.get("holm_p"))})
    lines = ["# Corrected five-comparison manuscript statistics", "", "Author-confirmed manuscript family; preregistration is not established. Holm correction includes all five mixed-metric tests separately per dataset. Original outputs are unchanged.", "", f"Paired percentile bootstrap: {protocol['bootstrap_resamples']:,} resamples; seed {protocol['bootstrap_seed']}. Intervals are unadjusted. All effectiveness scores use the 0–1 scale.", "", "| Dataset | New minus baseline | Metric | N | Mean difference | Bootstrap 95% CI | Holm p | Rank-biserial |", "|---|---|---|---:|---:|---|---:|---:|"]
    latex = [r"\begin{tabular}{lllrrrr}", r"\hline", r"Dataset & Comparison & Metric & Mean difference & Bootstrap 95\% CI & Rank-biserial & Holm $p$ \\", r"\hline"]
    for family in families:
        for row in family["contrasts"]:
            ci = row.get("bootstrap_ci_95_new_minus_baseline") or {}
            interval = f"[{ci['low']:.7g}, {ci['high']:.7g}]" if ci else "unavailable"
            delta = f"{row['mean_new_minus_baseline']:.7g}" if row.get("status") == "COMPUTED" else "unavailable"
            effect = f"{row['rank_biserial_new_minus_baseline']:.7g}" if row.get("status") == "COMPUTED" else "unavailable"
            display = formatted_p(row.get("holm_p"))
            lines.append(f"| {family['dataset']} | {row['new_system']} minus {row['baseline']} | {row['metric']} | {row.get('paired_count', '')} | {delta} | {interval} | {display} | {effect} |")
            ptex = r"$<10^{-12}$" if display == "< 1e-12" else display
            metric_label = "Token F1" if row['metric'] == "token_f1" else "Recall@5"
            latex.append(f"{family['dataset']} & {row['new_system']} minus {row['baseline']} & {metric_label} & {delta} & {interval} & {effect} & {ptex} " + r"\\")
    lines += ["", "A raw p value of 0.0 denotes floating-point underflow returned by SciPy, not a mathematically zero probability. Strict experimental compatibility issues are retained in JSON. These arithmetic results do not establish an identical source, endpoint, model snapshot, or environment across historical runs."]
    (output / "five-comparison-statistics.md").write_text("\n".join(lines) + "\n")
    latex += [r"\hline", r"\end{tabular}", "% Five mixed-metric tests per dataset; unadjusted paired bootstrap CIs; see JSON for full provenance."]
    (output / "five-comparison-statistics.tex").write_text("\n".join(latex) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/iet_manuscript_statistics.yaml")
    parser.add_argument("--run-ids", nargs="+", help="Explicitly select a completed reproduction batch rather than historical runs")
    args = parser.parse_args()
    result = recompute(args.project_root, args.output_dir, args.protocol, args.run_ids)
    print(json.dumps({f["dataset"]: f["status"] for f in result["families"]}))
    raise SystemExit(0 if all(f["status"] == "COMPUTED" for f in result["families"]) else 1)
