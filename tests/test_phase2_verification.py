import copy
import json
from pathlib import Path
import pytest

from textrag_lab.reporting.paper_export import (bootstrap_ci, paired_rank_biserial, statistical_summary, wilcoxon_test)
from textrag_lab.core.replay import compare_runs, equivalent, replay_manifest
from textrag_lab.core.runner import run_experiment
from scripts.reproducibility_demo import prepare_workspace
from test_comparison_statistics import make_run


def test_rank_biserial_averages_absolute_ties_and_omits_zeros():
    assert paired_rank_biserial([1, -2, 2, 0]) == pytest.approx(1 / 6)
    assert paired_rank_biserial([-1, 2, -2, 0]) == pytest.approx(-1 / 6)
    assert paired_rank_biserial([0, 0]) == 0
    assert paired_rank_biserial([]) is None
    with pytest.raises(ValueError, match="finite"):
        paired_rank_biserial([float("inf")])


def test_wilcoxon_known_exact_case_and_degenerate_bootstrap():
    result = wilcoxon_test([1, 2, 3])
    assert result["statistic"] == 0
    assert result["pvalue"] == pytest.approx(0.25)
    assert result["alternative"] == "two-sided"
    assert bootstrap_ci([1, 1, 1], iterations=2000, seed=20250806) == {"low": 1, "high": 1}


@pytest.mark.parametrize("missing", [None, float("inf"), float("nan")])
def test_statistics_refuse_incomplete_finite_pairs(tmp_path, missing):
    a = make_run(tmp_path, "a", "token_f1", {"q1": 1, "q2": 0})
    b = make_run(tmp_path, "b", "token_f1", {"q1": 1, "q2": 0})
    path = b["artifacts"]["metrics.json"]
    payload = json.loads(path.read_text())
    payload["per_query"][1]["token_f1"] = missing
    path.write_text(json.dumps(payload))
    result = statistical_summary([a, b], ["a", "b"], "token_f1")
    assert result["status"] == "unavailable"
    assert result["excluded_query_ids"] == ["q2"]


def test_replay_detects_embedded_sidecar_metric_contradiction(tmp_path):
    config = prepare_workspace(tmp_path, 2)
    original = run_experiment(tmp_path, config, "mock")
    report = replay_manifest(original["manifest_path"], tmp_path, tmp_path / "replay", execute=True)
    assert report["status"] == "PASS", report
    replay = Path(report["replay_run_dir"])
    path = replay / "metrics.json"
    payload = json.loads(path.read_text())
    payload["per_query"][0]["token_f1"] = 999
    path.write_text(json.dumps(payload))
    result = compare_runs(Path(original["run_dir"]), replay, report["ordered_query_ids"])
    assert result["checks"]["aggregate_metrics_equal"]
    assert not result["checks"]["persisted_metric_records_consistent"]


@pytest.mark.parametrize("mutation", ["source_files", "runtime", "dependencies"])
def test_manifest_rejects_incomplete_source_environment_identity(tmp_path, mutation):
    config = prepare_workspace(tmp_path, 2)
    original = run_experiment(tmp_path, config, "mock")
    manifest = copy.deepcopy(original["manifest"])
    if mutation == "source_files":
        manifest["execution"]["source_files"] = {}
    else:
        del manifest[mutation]
    original["manifest_path"].write_text(json.dumps(manifest))
    report = replay_manifest(original["manifest_path"], tmp_path, tmp_path / "replay", execute=True)
    assert report["status"] == "NOT_PERFORMED"
    assert not report["executed"]


def test_numeric_equivalence_does_not_accept_boolean_as_metric():
    assert not equivalent({"metric": True}, {"metric": 1}, 1e-12)


def test_legacy_absent_duplicate_summaries_restore_saved_config(tmp_path):
    config = prepare_workspace(tmp_path, 2)
    result = run_experiment(tmp_path, config, "mock")
    manifest = result["manifest"]
    manifest["schema_version"] = 1
    for key in ("temperature", "max_tokens", "api_style"):
        del manifest["generator"][key]
    result["manifest_path"].write_text(json.dumps(manifest))
    report = replay_manifest(result["manifest_path"], tmp_path, tmp_path / "legacy-replay", execute=True)
    assert report["status"] == "PASS", report
    assert any("restored from saved config" in w for w in report["validation"]["warnings"])


@pytest.mark.parametrize("expected", ["recorded-digest", "different-digest"])
def test_ollama_digest_guard_only_reads_metadata(monkeypatch, expected):
    from io import BytesIO
    from textrag_lab.generation.ollama_generator import verify_ollama_model_digest
    from textrag_lab.generation.base import GeneratorError
    urls = []
    def metadata(url, timeout):
        urls.append(url)
        payload = {"models": [{"name": "llama3.1:8b", "digest": "recorded-digest"}]} if url.endswith("tags") else {"version": "fixture-version"}
        return BytesIO(json.dumps(payload).encode())
    monkeypatch.setattr("urllib.request.urlopen", metadata)
    if expected == "recorded-digest":
        result = verify_ollama_model_digest("http://localhost:11434", "llama3.1:8b", expected)
        assert result["runtime_version"] == "fixture-version"
    else:
        with pytest.raises(GeneratorError, match="digest differs"):
            verify_ollama_model_digest("http://localhost:11434", "llama3.1:8b", expected)
    assert all(url.endswith(("/api/tags", "/api/version")) for url in urls)
