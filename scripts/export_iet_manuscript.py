#!/usr/bin/env python3
"""Generate the author-defined Tables 4–6 and Figures 2–4 from saved records.

No inference. Table 6 contains historical empirical validation; fresh software
validation belongs in the separate release report. Explicit ten-run selections
allow the same procedure to replace historical results after the frozen study.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
from scripts.recompute_manuscript_statistics import read_saved_run
from textrag_lab.fingerprints import file_fingerprint
from textrag_lab.core.manifest import query_ids_fingerprint

SYSTEMS = ["No-RAG", "BM25-RAG", "Dense-RAG", "Hybrid-RAG", "Rerank-RAG"]
def system_label(system):
    return system if system == "No-RAG" else system.removesuffix("-RAG")

METRICS = {"exact_match": "Exact Match", "token_f1": "Token F1", "contains_answer": "Contains-answer rate",
    "recall_at_k": "Recall@5", "mrr": "MRR", "ndcg": "nDCG", "map": "MAP", "latency_seconds": "Mean latency (s/query)"}


def tex(text):
    return str(text).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def write_table(output, name, columns, rows, *, best=None):
    with (output / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns); w.writeheader(); w.writerows(rows)
    latex = [r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{" + "l" * len(columns) + "}", r"\hline",
             " & ".join(tex(c) for c in columns) + r" \\", r"\hline"]
    md = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        cells, mcells = [], []
        for c in columns:
            v = row[c]; val = "N/A" if v is None else f"{v:.6f}" if isinstance(v, (float, int)) else str(v)
            bold = best and c in best.get(row.get("Dataset"), {}) and v is not None and math.isclose(v, best[row['Dataset']][c], rel_tol=0, abs_tol=1e-12)
            cells.append(r"\textbf{" + tex(val) + "}" if bold else tex(val))
            mcells.append("**" + val + "**" if bold else val)
        latex.append(" & ".join(cells) + r" \\"); md.append("| " + " | ".join(mcells) + " |")
    latex += [r"\hline", r"\end{tabular}}"]
    (output / (name + ".tex")).write_text("\n".join(latex) + "\n")
    (output / (name + ".md")).write_text("\n".join(md) + "\n")


def export(root, output, statistics_dir, audit_path, *, run_ids=None, label="historical"):
    stats = json.loads((statistics_dir / "five-comparison-statistics.json").read_text())
    if any(f["status"] != "COMPUTED" for f in stats["families"]) or stats["protocol"]["bootstrap_resamples"] != 10000:
        raise ValueError("Complete 10000-resample five-test statistics required")
    selected = set(stats["input_checksums"]) if run_ids is None else set(run_ids)
    if len(selected) != 10 or (run_ids is not None and len(run_ids) != 10) or selected != set(stats["input_checksums"]):
        raise ValueError("Exactly the same ten unique run IDs as the statistical export required")
    saved = {}
    for rid in selected:
        if Path(rid).name != rid:
            raise ValueError("Run IDs must be directory names")
        run = read_saved_run(root / "runs" / rid, 3000)
        for file, digest in stats["input_checksums"][rid].items():
            if file_fingerprint(run["directory"] / file) != digest:
                raise ValueError("Statistical export uses different saved records")
        c = run["manifest"]["config"]; key = c["dataset_id"], c["technique_id"]
        if key in saved: raise ValueError("Duplicate experimental condition")
        saved[key] = run
    if set(saved) != {(d, s) for d in ["squad", "hotpotqa"] for s in SYSTEMS}:
        raise ValueError("The exact two-dataset five-system matrix is required")
    output.mkdir(parents=True, exist_ok=False)
    rows, cells, sources, best, latency_definitions = [], [], {}, {}, []
    for dataset in ["squad", "hotpotqa"]:
        ids = saved[dataset, SYSTEMS[0]]["ids"]
        for system in SYSTEMS:
            run = saved[dataset, system]; rid = run["directory"].name
            if run["ids"] != ids: raise ValueError("Query pairing differs within dataset")
            sources[rid] = {"dataset": dataset, "system": system, "ordered_query_count": len(ids),
                "query_ids_fingerprint": query_ids_fingerprint(ids),
                "files": {p.name: file_fingerprint(p) for p in run["directory"].iterdir() if p.name in {"run_manifest.json", "metrics.json", "per_query_metrics.jsonl", "predictions.jsonl", "retrieved_contexts.jsonl"}},
                "metric_record_source": "per_query_metrics.jsonl" if (run["directory"] / "per_query_metrics.jsonl").exists() else "metrics.json#/per_query"}
            row = {"Dataset": "SQuAD" if dataset == "squad" else "HotpotQA", "System": system_label(system)}
            for metric, column in METRICS.items():
                if system == "No-RAG" and metric in {"recall_at_k", "mrr", "ndcg", "map"}:
                    value = None
                else:
                    vector = [r.get(metric) for r in run["rows"]]
                    if any(isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v) for v in vector):
                        raise ValueError(f"Missing/nonfinite {rid}/{metric}")
                    value = sum(vector) / len(vector)
                    aggregate_key = "average_latency_seconds" if metric == "latency_seconds" else metric
                    recorded = run["metrics"]["metrics"][aggregate_key]
                    if metric == "latency_seconds":
                        latency_definitions.append({"run_id":rid,"reported_mean_query_timer_seconds":value,"saved_evaluation_wall_time_divided_by_query_count":recorded,"difference_seconds":value-recorded,
                            "definition":"Query timer covers retrieval/generation; evaluation wall timer also includes scoring, persistence and loop overhead. Table 4/Figure 4 use the arithmetic mean of persisted query timers."})
                    elif not math.isclose(value, recorded, rel_tol=1e-10, abs_tol=1e-12):
                        raise ValueError(f"Saved aggregate inconsistent with query records: {rid}/{metric}")
                row[column] = value
                cells.append({"table": 4, "dataset": dataset, "system": system, "column": column, "value": value,
                    "run_id": rid, "source": sources[rid]["metric_record_source"], "json_field": metric,
                    "aggregation": "arithmetic mean of 3000 ordered rows" if value is not None else "not applicable to No-RAG"})
            rows.append(row)
        name = "SQuAD" if dataset == "squad" else "HotpotQA"
        best[name] = {c: max(r[c] for r in rows if r["Dataset"] == name and r[c] is not None) for c in list(METRICS.values())[:-1]}
    write_table(output, "table4-main-results", ["Dataset", "System", *METRICS.values()], rows, best=best)
    for suffix in ["csv", "tex", "md", "json"]:
        shutil.copyfile(statistics_dir / ("five-comparison-statistics." + suffix), output / ("table5-paired-comparisons." + suffix))
    audit = json.loads(audit_path.read_text()); empirical = []
    for p in audit["profiles"]:
        d = p["dataset_id"]; rr = [saved[d,s] for s in SYSTEMS]; counts=p["counts"]; diagnostics=p["statistics"]
        entries = [
            ("Dataset validity", "Prepared full-profile audit: corpus, queries and qrels", f"{counts['corpus_rows']} documents; {counts['query_rows']} queries; {counts['qrels_rows']} qrels; {len(p['errors'])} errors; {len(p['warnings'])} warnings. Leakage scan sampled, not an absence proof."),
            ("Duplicate-content diagnostics", "Normalized document/question text groups", f"{diagnostics['repeated_document_text_groups']} repeated document-text groups; {diagnostics['repeated_query_text_groups']} repeated question-text groups; no query removal."),
            ("Deterministic query pairing", "Manifest IDs and all persisted output rows", f"{len(rr[0]['ids'])} unique IDs in identical order across five systems; fingerprint {query_ids_fingerprint(rr[0]['ids'])}"),
            ("Run completeness", "Predictions, retrieval evidence and metric record identity checks", f"Five complete {label} runs; 3000 records per run; 15000 question-system records."),
            ("Provenance capture", "Run manifests and current artifact hash checks", f"Manifest schemas: {sorted(set(r['manifest'].get('schema_version',1) for r in rr))}; {sum(bool(r['manifest'].get('execution')) for r in rr)}/5 include executable-source identity; {sum(bool(r['manifest'].get('generator',{}).get('digest')) for r in rr)}/5 include serving model digest. Historical endpoint and immutable model identities remain UNKNOWN; current measured hashes do not restore them."),
            ("Content-equivalence-aware scoring", "Saved content policy and persisted score vectors", "sha256_normalized_document_text_v1; metric means match per-query records. Independent F1/Recall recalculation evidence retained separately."),
            ("Paired statistical reproducibility", "Five-comparison statistics with exact query pairing", "Five mixed-metric Holm tests; 10000 paired bootstrap resamples, seed 20250806; two-sided Wilcoxon; signed rank-biserial. See independent verification and repeat checks.")]
        for prop, evidence, observed in entries:
            empirical.append({"Property": f"{d}: {prop}", "Validation evidence": evidence, "Observed result": observed})
    write_table(output, "table6-empirical-validation", ["Property", "Validation evidence", "Observed result"], empirical)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "svg.hashsalt": "textrag-iet", "pdf.fonttype":42})
    figures = {}
    for number, metrics, systems, title in [(2,["Recall@5","MRR","nDCG"],SYSTEMS[1:],"Retrieval effectiveness"), (3,["Token F1","Contains-answer rate"],SYSTEMS,"Answer quality")]:
        fig, axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
        plotted=[]
        for ax, dataset in zip(axes,["SQuAD","HotpotQA"]):
            subset=[r for r in rows if r['Dataset']==dataset and r['System'] in [system_label(s) for s in systems]]
            width=.8/len(metrics)
            for i, metric in enumerate(metrics):
                xs=[j+(i-(len(metrics)-1)/2)*width for j in range(len(subset))]
                ax.bar(xs,[r[metric] for r in subset],width,label=metric)
                plotted += [{"Dataset":dataset,"System":r['System'],"Metric":metric,"Value":r[metric]} for r in subset]
            ax.set_xticks(range(len(subset)),[r['System'] for r in subset]);ax.set_ylim(0,1);ax.set_title(dataset);ax.set_ylabel("Score (0–1)");ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=len(metrics), fontsize=9);fig.suptitle(f"{label.capitalize()} results: {title}")
        name=f"figure{number}"; figures[name]=plotted
        for fmt in ["pdf","svg","png"]: fig.savefig(output/(name+'.'+fmt),dpi=180,metadata={"Date":None} if fmt=="svg" else {"CreationDate":None,"ModDate":None} if fmt=="pdf" else {})
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained');points=[]
    for dataset,marker,color in [("SQuAD","o","#2166ac"),("HotpotQA","s","#b2182b")]:
        subset=[r for r in rows if r['Dataset']==dataset]
        ax.scatter([r['Mean latency (s/query)'] for r in subset],[r['Token F1'] for r in subset],marker=marker,color=color,label=dataset)
        offsets = [(6,8),(-45,-20),(-58,12),(-18,28),(8,13)] if dataset=='SQuAD' else [(-10,8),(-42,-18),(8,-16),(-50,10),(-42,12)]
        for i,r in enumerate(subset):
            ax.annotate(r['System'],(r['Mean latency (s/query)'],r['Token F1']),xytext=offsets[i],textcoords='offset points',fontsize=8,color=color,arrowprops={'arrowstyle':'-','color':color,'lw':.6})
            points.append({"Dataset":dataset,"System":r['System'],"latency_seconds":r['Mean latency (s/query)'],"token_f1":r['Token F1']})
    ax.set_xlabel('Mean latency per query (seconds)');ax.set_ylabel('Token F1');ax.set_ylim(0,max(r['Token F1'] for r in rows)*1.3);ax.margins(x=.08);ax.grid(alpha=.2);ax.legend();ax.set_title(f'{label.capitalize()} results: quality–latency trade-off')
    for fmt in ['pdf','svg','png']:fig.savefig(output/('figure4.'+fmt),dpi=180,metadata={"Date":None} if fmt=='svg' else {"CreationDate":None,"ModDate":None} if fmt=='pdf' else {})
    plt.close(fig);figures['figure4']=points
    for name,records in figures.items():
        with (output/(name+'-data.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    provenance={"label":label,"new_inference":False,"sources":sources,"table4_cells":cells,"latency_definitions":latency_definitions,"table5_statistics_sha256":file_fingerprint(statistics_dir/'five-comparison-statistics.json'),"table6_audit_sha256":file_fingerprint(audit_path),"table6_source":str(audit_path),"figures":figures,"figure_mapping":"Every plotted point maps by dataset/system/metric to table4_cells and source-run checksums.","scope":"Historical measured latencies are observational and environment-dependent; no stochastic equivalence claim."}
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2,sort_keys=True)+'\n')
    (output/'README.md').write_text(f'# {label.capitalize()} manuscript artifacts\n\nTables 4–6 and Figures 2–4 generated from ten persisted runs, with no inference. Scores use 0–1; latency uses seconds/query. Retrieval metrics are N/A for No-RAG. Best effectiveness values within each dataset are bold; latency is not bold. Table 5 uses 10000 unadjusted paired-bootstrap resamples, seed 20250806, and five mixed-metric Holm tests per dataset. Historical effective endpoint and immutable model identities remain UNKNOWN. Table 6 describes {label} empirical checks; fresh software validation is separate.\n\nLatency is the arithmetic mean of saved per-query timers (retrieval/generation). The original aggregate average_latency_seconds measures the whole evaluation loop divided by N, including scoring/persistence overhead, and differs for all ten historical runs. Both are recorded in provenance.json; no historical values are rewritten.\n\nLaTeX tables use graphicx for resizing. Figure PDF/SVG are vector outputs; PNG is a review preview. CSV contains full numeric precision. Provenance links values and figure coordinates to source runs and checksums.\n')
    return provenance


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project-root',type=Path,default=ROOT);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--statistics-dir',type=Path,required=True);p.add_argument('--dataset-audit',type=Path,required=True);p.add_argument('--run-ids',nargs='+');p.add_argument('--label',choices=['historical','prospective'],default='historical');a=p.parse_args()
    result=export(a.project_root,a.output_dir,a.statistics_dir,a.dataset_audit,run_ids=a.run_ids,label=a.label)
    print(json.dumps({'source_runs':len(result['sources']),'new_inference':False,'label':a.label}))
