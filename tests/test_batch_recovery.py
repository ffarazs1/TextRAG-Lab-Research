from dataclasses import replace
from types import SimpleNamespace
import pytest

from scripts.reproducibility_demo import prepare_workspace
from textrag_lab.core.checkpoint import create_batch_checkpoint, load_batch_checkpoint, update_batch_simulation, ExperimentPaused
from textrag_lab.ui import pages


def test_batch_recovers_completed_run_before_batch_commit(tmp_path, monkeypatch):
    config = prepare_workspace(tmp_path, 2)
    config = replace(config, simulation_batch_id="recover", simulation_batch_name="Recovery", simulation_name="first")
    create_batch_checkpoint(tmp_path, batch_id="recover", batch_name="Recovery", simulations=[{"name": "first", "config": config}])
    result = pages.run_experiment(tmp_path, config, "mock")
    run_id = result["run_dir"].name
    update_batch_simulation(tmp_path, "recover", 0, run_id=run_id, status="running")
    monkeypatch.setattr(pages, "temporary_api_key_for_provider", lambda _: None)
    monkeypatch.setattr(pages, "run_experiment", lambda *a, **k: pytest.fail("Must not execute completed simulation again"))
    pages.resume_batch_checkpoint(tmp_path, "recover", SimpleNamespace(write=lambda _: None), lambda *args: None)
    batch = load_batch_checkpoint(tmp_path, "recover")
    assert batch["batch_status"] == "completed"
    assert batch["simulations"][0]["run_id"] == run_id


def test_batch_persists_run_identity_before_query_and_resumes(tmp_path, monkeypatch):
    config = prepare_workspace(tmp_path, 2)
    create_batch_checkpoint(tmp_path, batch_id="recover", batch_name="Recovery", simulations=[{"name": "first", "config": config}])
    monkeypatch.setattr(pages, "temporary_api_key_for_provider", lambda _: None)
    monkeypatch.setattr(pages, "run_control_decision", lambda _: "pause")
    def check_progress(*args):
        assert load_batch_checkpoint(tmp_path, "recover")["simulations"][0]["run_id"]
    with pytest.raises(ExperimentPaused):
        pages.resume_batch_checkpoint(tmp_path, "recover", SimpleNamespace(write=lambda _: None), check_progress)
    before = load_batch_checkpoint(tmp_path, "recover")
    monkeypatch.setattr(pages, "run_control_decision", lambda _: "")
    pages.resume_batch_checkpoint(tmp_path, "recover", SimpleNamespace(write=lambda _: None), check_progress)
    after = load_batch_checkpoint(tmp_path, "recover")
    assert after["simulations"][0]["run_id"] == before["simulations"][0]["run_id"]
    assert after["batch_status"] == "completed"
