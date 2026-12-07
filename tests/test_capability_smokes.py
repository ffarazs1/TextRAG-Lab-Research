import importlib
import os
from pathlib import Path

import pytest
import yaml

from scripts.validate_capabilities import EXTERNAL_TECHNIQUES, implementation, prepare_smoke_workspace, smoke_technique

ROOT = Path(__file__).resolve().parents[1]
DATASETS = yaml.safe_load((ROOT / "registry/datasets.yaml").read_text())["datasets"]
TECHNIQUES = yaml.safe_load((ROOT / "registry/techniques.yaml").read_text())["techniques"]
IMPLEMENTED = [entry for entry in TECHNIQUES if entry["status"] == "implemented"]


@pytest.mark.parametrize("entry", DATASETS, ids=lambda e: e["dataset_id"])
def test_dataset_adapter_load_contract(entry):
    module, symbol = implementation("datasets", entry)
    assert callable(getattr(importlib.import_module(module), symbol))
    assert entry["default_mode"] in entry["modes"]


@pytest.fixture(scope="module")
def smoke_workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("capability-smoke")
    prepare_smoke_workspace(root, include_neural=os.getenv("TEXTRAG_TEST_NEURAL") == "1")
    return root


@pytest.mark.parametrize("entry", IMPLEMENTED, ids=lambda e: e["name"])
def test_implemented_technique_real_offline_execution(entry, smoke_workspace):
    if entry["name"] in EXTERNAL_TECHNIQUES and os.getenv("TEXTRAG_TEST_NEURAL") != "1":
        pytest.skip("Offline suite: actual neural embedding/reranker weights required")
    result = smoke_technique(smoke_workspace, entry["name"])
    assert result["status"] == "PASS", result
