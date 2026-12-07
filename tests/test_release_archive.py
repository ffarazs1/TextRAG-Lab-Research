from __future__ import annotations

import zipfile
from pathlib import Path

from scripts.build_release_archive import build_archive, sha256_file, write_checksums
from scripts.write_release_checksums import is_release_artifact


def test_release_archive_excludes_runtime_state_and_secrets(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    write(project / "README.md", "# demo\n")
    write(project / "src" / "textrag_lab" / "__init__.py", "__version__ = '0.1.0'\n")
    write(project / "src" / "textrag_lab" / "datasets" / "adapter.py", "ADAPTER = True\n")
    write(project / "datasets" / "fixture.jsonl", "{}\n")
    write(project / "runs" / "run_1" / "metrics.json", "{}\n")
    write(project / "evidence" / "workspace" / "private_run.json", "{}\n")
    write(project / "publication_exports" / "table.csv", "private\n")
    write(project / "configs" / "study copy.yaml", "private: duplicate\n")
    write(project / "indexes" / "index.bin", "index\n")
    write(project / "chunks" / "chunks.jsonl", "{}\n")
    write(project / "plugins" / "local_plugin" / "technique.py", "SECRET = True\n")
    write(project / ".env", "OPENROUTER_API_KEY=secret\n")
    write(project / ".env.example", "OPENROUTER_API_KEY=\n")
    write(project / ".venv" / "pyvenv.cfg", "venv\n")
    write(project / "__pycache__" / "module.pyc", "cache\n")
    write(project / "coverage.xml", "<coverage />\n")
    write(project / "coverage-whole.xml", "<coverage />\n")
    write(project / "coverage-core.xml", "<coverage />\n")

    archive_path = tmp_path / "release.zip"
    members = build_archive(project, archive_path, "0.1.0")

    assert "textrag-lab-v0.1.0/README.md" in members
    assert "textrag-lab-v0.1.0/.env.example" in members
    assert "textrag-lab-v0.1.0/src/textrag_lab/datasets/adapter.py" in members
    assert all(top_level(member) != "datasets" for member in members)
    assert all(top_level(member) != "runs" for member in members)
    assert all(top_level(member) not in {"evidence", "publication_exports"} for member in members)
    assert all(not member.endswith("study copy.yaml") for member in members)
    assert all(top_level(member) != "indexes" for member in members)
    assert all(top_level(member) != "chunks" for member in members)
    assert all(top_level(member) != "plugins" for member in members)
    assert all(".env" not in member or member.endswith(".env.example") for member in members)
    assert all(not member.endswith("coverage.xml") for member in members)
    assert all(not member.endswith("coverage-whole.xml") for member in members)
    assert all(not member.endswith("coverage-core.xml") for member in members)
    with zipfile.ZipFile(archive_path) as archive:
        assert sorted(archive.namelist()) == members

    checksum_path = tmp_path / "release.sha256"
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    write_checksums(checksum_path, (archive_path, manifest_path), tmp_path)
    checksum_text = checksum_path.read_text(encoding="utf-8")
    assert f"{sha256_file(archive_path)}  release.zip" in checksum_text
    assert f"{sha256_file(manifest_path)}  manifest.json" in checksum_text
    assert is_release_artifact(archive_path)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def top_level(member: str) -> str:
    parts = member.split("/")
    return parts[1] if len(parts) > 1 else ""
