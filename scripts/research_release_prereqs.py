"""Read-only guards for a prospective frozen study; never invokes generation."""
from __future__ import annotations
import hashlib
import json
import subprocess
import sys
import urllib.request
import yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from textrag_lab.fingerprints import file_fingerprint


def study_implementation_identity(root: Path = ROOT) -> dict:
    """Pin orchestration, registries, analysis protocol and packaging as well as package code."""
    paths = set()
    for directory, pattern in (("src/textrag_lab", "*.py"), ("scripts", "*.py"), ("registry", "*.yaml"), ("configs", "*.yaml")):
        paths.update(p for p in (root / directory).rglob(pattern)
                     if p.name != "user_settings.yaml" and " copy" not in p.name)
    paths.update(root / name for name in ("pyproject.toml", "setup.py", "MANIFEST.in", "requirements-lock-py312.txt", "requirements-lock.txt", "requirements.txt"))
    files = {p.relative_to(root).as_posix(): file_fingerprint(p) for p in sorted(paths) if p.is_file()}
    return {"sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), "files": files}


def normalized_freeze(text: str) -> list[str]:
    # The executable-source hash pins this package independently of installation
    # mode. Other package versions remain exact, including build/test tools.
    return sorted(line.strip().lower().replace("_", "-") for line in text.splitlines()
                  if line.strip() and not line.lower().startswith(("textrag-lab", "textrag_lab", "#")))


def check_prerequisites(assets: dict, environment_file: Path, endpoint: str, release_tag: str | None,
                        *, verify_tag: bool = True) -> dict:
    errors = []
    approved = yaml.safe_load((ROOT / "configs/iet_study_model_identity.yaml").read_text())
    if assets.get("ollama", {}).get("manifest_sha256") != approved["ollama_digest"]:
        errors.append("Current Ollama digest differs from author-approved identity")
    for category in ("embedding", "reranker"):
        if assets.get(category, {}).get("revision") != approved[category + "_revision"]:
            errors.append(f"Current {category} snapshot differs from author-approved identity")
    for category in ("ollama", "embedding", "reranker"):
        item = assets.get(category, {})
        if item.get("status") != "VERIFIED_LOCAL_SNAPSHOT":
            errors.append(f"Model snapshot unverified: {category}")
            continue
        files = item.get("blobs", []) if category == "ollama" else item.get("files", [])
        for row in files:
            path = Path(row["path"]) if category == "ollama" else Path(item["snapshot_path"]) / row["path"]
            digest = row["actual_sha256"] if category == "ollama" else row["sha256"]
            if not path.is_file() or file_fingerprint(path) != digest:
                errors.append(f"Model file changed/unavailable: {path}")
        if category != "ollama":
            ref = Path(item["snapshot_path"]).parents[1] / "refs/main"
            if not ref.is_file() or ref.read_text().strip() != item["revision"]:
                errors.append(f"Model loader ref differs from frozen snapshot: {category}")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True, check=True).stdout
    expected = environment_file.read_text()
    if normalized_freeze(freeze) != normalized_freeze(expected):
        errors.append("Installed environment differs from frozen environment")
    if sys.version_info[:2] != (3, 12):
        errors.append("Study environment must use supported Python 3.12")
    metadata = {}
    try:
        for route in ("version", "tags"):
            with urllib.request.urlopen(endpoint.rstrip("/") + "/api/" + route, timeout=5) as response:
                data = json.load(response)
            metadata[route] = data if route == "version" else {"models": [m for m in data.get("models", []) if m.get("name") == "llama3.1:8b"]}
        models = metadata["tags"]["models"]
        if len(models) != 1 or models[0].get("digest") != assets.get("ollama", {}).get("manifest_sha256"):
            errors.append("Serving Ollama digest does not match frozen local model snapshot")
        if metadata["version"].get("version") != approved["ollama_version"]:
            errors.append("Current Ollama runtime version differs from author-approved identity; explicit approval required")
    except Exception as exc:
        errors.append(f"Ollama metadata unavailable: {type(exc).__name__}: {exc}")
    if verify_tag:
        if not release_tag:
            errors.append("No approved frozen research release tag supplied")
        else:
            tag = subprocess.run(["git", "rev-parse", release_tag + "^{commit}"], cwd=ROOT, capture_output=True, text=True)
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
            dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True)
            tracked = set(subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines())
            untracked_implementation = set(study_implementation_identity()["files"]) - tracked
            if tag.returncode or tag.stdout != head.stdout or dirty.stdout or untracked_implementation:
                errors.append("Release tag must resolve to the reviewed clean source commit")
    return {"status": "READY" if not errors else "NOT_READY", "blockers": errors, "current_ollama_metadata": metadata,
        "environment_sha256": hashlib.sha256("\n".join(normalized_freeze(expected)).encode()).hexdigest(),
        "python": sys.version, "release_tag": release_tag, "inference_performed": False}
