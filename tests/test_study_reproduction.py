import pytest
from scripts.run_frozen_study import run_plan
from scripts.prepare_study_reproduction import supplement_endpoint


def test_full_study_execution_is_explicitly_gated(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text('{"status":"PREPARED"}')
    with pytest.raises(ValueError, match="execute-study"):
        run_plan(plan, tmp_path, "test")


def test_operator_supplement_preserves_historical_manifest():
    manifest = {"config": {"generator_mode": "ollama"}, "generator": {}}
    resolved = supplement_endpoint(manifest, "http://localhost:11434")
    assert "generator_base_url" not in manifest["config"]
    assert resolved["config"]["generator_base_url"] == "http://localhost:11434"
    assert resolved["config"]["generator_api_style"] is None
    assert supplement_endpoint(manifest, None) == manifest


def test_study_statistics_preserve_strict_issues_and_reject_query_mismatch(tmp_path):
    from test_comparison_statistics import make_run
    from scripts.export_study_statistics import export_statistics
    a = make_run(tmp_path, "a", "token_f1", {"q1": 0.5, "q2": 0.2})
    b = make_run(tmp_path, "b", "token_f1", {"q1": 0.4, "q2": 0.1})
    b["reranker_model"] = "declared intervention"
    result = export_statistics([a, b], tmp_path / "export")
    row = next(r for r in result["rows"] if r["metric"] == "token_f1")
    assert row["study_statistics"]["status"] == "computed"
    assert "reranker_model_mismatch" in row["strict_compatibility"]["issues"]
    b["corpus_fingerprint"] = "changed"
    result = export_statistics([a, b], tmp_path / "export2")
    row = next(r for r in result["rows"] if r["metric"] == "token_f1")
    assert row["study_statistics"]["status"] == "non_comparable"


def test_historical_data_audit_does_not_require_provider_endpoint(tmp_path):
    from scripts.reproducibility_demo import prepare_workspace
    from scripts.prepare_study_reproduction import audit_historical_artifacts
    from textrag_lab.core.runner import run_experiment
    config = prepare_workspace(tmp_path, 2)
    result = run_experiment(tmp_path, config, "mock")
    manifest = result["manifest"]
    del manifest["config"]["generator_base_url"]
    audit = audit_historical_artifacts(tmp_path, result["manifest_path"], manifest)
    assert not audit["errors"]
    assert audit["output_query_counts"]["predictions.jsonl"] == 2
    assert audit["verified_input_fingerprints"]["bm25_index"]
