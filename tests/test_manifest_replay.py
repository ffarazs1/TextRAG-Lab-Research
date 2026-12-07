import json
from pathlib import Path

import pytest

from scripts.reproducibility_demo import prepare_workspace
from textrag_lab.core.replay import compare_runs, replay_manifest
from textrag_lab.core.runner import run_experiment
from textrag_lab.evaluation.evaluator import queries_by_id, EvaluationError


@pytest.fixture
def original(tmp_path):
    config = prepare_workspace(tmp_path, 3)
    result = run_experiment(tmp_path, config, "mock")
    return tmp_path, result


def test_real_bm25_manifest_replay(original):
    root, result = original
    report = replay_manifest(result["manifest_path"], root, root / "replay", execute=True)
    assert report["status"] == "PASS", report
    assert all(report["comparison"]["checks"].values())
    assert report["original_run_id"] != report["replay_run_id"]
    assert (root / "replay/reproducibility_report.md").exists()
    assert report["comparison"]["paired_token_f1_statistics"]["paired_count"] == 3


@pytest.mark.parametrize("target", ["corpus", "queries", "qrels", "chunks", "bm25_index", "predictions.jsonl"])
def test_modified_artifact_rejected_before_execution(original, target):
    root, result = original
    manifest = result["manifest"]
    if target in ("corpus", "queries", "qrels"):
        path = Path(manifest["dataset"][target + "_path"])
    elif target in manifest["artifacts"]:
        path = Path(manifest["artifacts"][target]["path"])
    else:
        path = Path(result["run_dir"]) / target
    with path.open("ab") as f:
        f.write(b"\n")
    report = replay_manifest(result["manifest_path"], root, root / "replay", execute=True)
    assert report["status"] == "NOT_PERFORMED"
    assert "fingerprint mismatch" in report["reason"]
    assert not report["executed"]
    assert report["replay_run_id"] is None


@pytest.mark.parametrize("mutation", ["missing_config", "generator", "order", "source", "profile", "missing_artifact"])
def test_manifest_validation_rejects_inconsistency(original, mutation):
    root, result = original
    m = result["manifest"]
    if mutation == "missing_config":
        del m["config"]["embedding_model"]
    elif mutation == "generator":
        m["generator"]["model"] = "different"
    elif mutation == "order":
        m["query_selection"]["query_ids"].reverse()
    elif mutation == "source":
        m["execution"]["source_sha256"] = "different"
    elif mutation == "profile":
        m["config"]["dataset_mode"] = "full"
    else:
        Path(m["artifacts"]["bm25_index"]["path"]).unlink()
    result["manifest_path"].write_text(json.dumps(m))
    report = replay_manifest(result["manifest_path"], root, root / "replay", execute=True)
    assert report["status"] == "NOT_PERFORMED"


def test_historical_schema_one_can_replay_with_explicit_limitations(original):
    root, result = original
    m = result["manifest"]
    m["schema_version"] = 1
    del m["execution"], m["outputs"]
    result["manifest_path"].write_text(json.dumps(m))
    report = replay_manifest(result["manifest_path"], root, root / "replay", execute=True)
    assert report["status"] == "PASS"
    assert report["validation"]["warnings"]


def test_legacy_embedded_metrics_replay_without_modifying_original(original):
    root, result = original
    manifest = result["manifest"]
    manifest["schema_version"] = 1
    del manifest["execution"], manifest["outputs"]
    result["manifest_path"].write_text(json.dumps(manifest))
    sidecar = Path(result["run_dir"]) / "per_query_metrics.jsonl"
    sidecar.unlink()
    report = replay_manifest(result["manifest_path"], root, root / "replay", execute=True)
    assert report["status"] == "PASS", report
    assert report["comparison"]["byte_equal"]["per_query_metrics.jsonl"] is None
    assert not sidecar.exists()


def test_validation_only_does_not_execute(original):
    root, result = original
    report = replay_manifest(result["manifest_path"], root, root / "validation")
    assert report["status"] == "VALIDATED"
    assert not report["executed"]


def test_original_and_existing_output_are_never_overwritten(original):
    root, result = original
    before = result["manifest_path"].read_bytes()
    with pytest.raises(ValueError, match="separate"):
        replay_manifest(result["manifest_path"], root, Path(result["run_dir"]))
    with pytest.raises(FileExistsError):
        replay_manifest(result["manifest_path"], root, root)
    assert result["manifest_path"].read_bytes() == before


def test_executed_mismatch_is_distinct_from_unavailable(original, monkeypatch):
    root, result = original
    from textrag_lab.techniques import bm25_rag
    monkeypatch.setattr(bm25_rag, "MOCK_ANSWER", "A changed output")
    report = replay_manifest(result["manifest_path"], root, root / "replay", execute=True)
    assert report["status"] == "FAIL"
    assert report["executed"]
    assert not report["comparison"]["checks"]["per_query_outputs_equal"]


def test_provider_execution_error_is_not_reproducibility_failure(original, monkeypatch):
    root, result = original
    monkeypatch.setattr("textrag_lab.core.replay.run_experiment", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("provider unavailable")))
    report = replay_manifest(result["manifest_path"], root, root / "replay", execute=True)
    assert report["status"] == "EXECUTION_FAILED"
    assert not report["executed"]
    assert not report["comparison"]


def test_duplicate_ids_are_rejected():
    with pytest.raises(EvaluationError, match="duplicates"):
        queries_by_id([{"id": "q"}], ["q", "q"])
    with pytest.raises(EvaluationError, match="duplicate IDs"):
        queries_by_id([{"id": "q"}, {"id": "q"}], ["q"])


def test_numeric_tolerance_and_rank_order_are_separate(original):
    root, result = original
    report = replay_manifest(result["manifest_path"], root, root / "replay", execute=True)
    replay = Path(report["replay_run_dir"])
    path = replay / "retrieved_contexts.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["retrieved_docs"][0]["score"] += 1e-13
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    comparison = compare_runs(Path(result["run_dir"]), replay, report["ordered_query_ids"])
    assert comparison["checks"]["retrieval_evidence_equal"]
    assert comparison["checks"]["retrieval_rankings_equal"]
    rows[0]["retrieved_docs"].reverse()
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    comparison = compare_runs(Path(result["run_dir"]), replay, report["ordered_query_ids"])
    assert not comparison["checks"]["retrieval_rankings_equal"]


def test_unresolved_ollama_endpoint_rejected_without_requesting_provider(original):
    from textrag_lab.core.replay import restore_config, ReplayValidationError
    _, result = original
    manifest = result["manifest"]
    manifest["config"]["generator_mode"] = "ollama"
    with pytest.raises(ReplayValidationError, match="endpoint is unresolved"):
        restore_config(manifest)
