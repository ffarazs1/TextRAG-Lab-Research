#!/usr/bin/env python3
"""Build a clean source archive for a citable TextRAG-Lab release."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from textrag_lab import __version__  # noqa: E402


EXCLUDED_DIR_NAMES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "htmlcov",
}
EXCLUDED_TOP_LEVEL_DIRS = {
    "chunks",
    "datasets",
    "indexes",
    "plugins",
    "runs",
    "evidence",
    "publication_exports",
}
EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".coverage",
}
EXCLUDED_FILENAMES = {
    ".DS_Store",
    ".coverage",
    "coverage.xml",
    "coverage-core.xml",
    "coverage-whole.xml",
    "environment-freeze.txt",
    "environment-platform.txt",
    "environment-python.txt",
    "user_settings.yaml",
}
EXCLUDED_SECRET_NAMES = {
    ".env",
    ".env.local",
}
EXCLUDED_SECRET_SUFFIXES = {
    ".pem",
    ".key",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--version", default=__version__)
    parser.add_argument("--inspect", action="store_true", help="Print archive contents after building.")
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    output_dir = (args.output_dir or project_root / "dist").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"textrag-lab-v{args.version}-source.zip"
    archive_path = output_dir / archive_name
    members = build_archive(project_root, archive_path, args.version)
    manifest = {
        "archive": str(archive_path),
        "version": args.version,
        "member_count": len(members),
        "members": members,
    }
    manifest_path = output_dir / f"textrag-lab-v{args.version}-source-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    checksum_path = output_dir / f"textrag-lab-v{args.version}-source.sha256"
    write_checksums(checksum_path, (archive_path, manifest_path), output_dir)
    print(f"Wrote {archive_path}")
    print(f"Wrote {manifest_path}")
    print(f"Wrote {checksum_path}")
    if args.inspect:
        for member in members:
            print(member)
    return 0


def build_archive(project_root: Path, archive_path: Path, version: str) -> list[str]:
    """Write a zip archive and return included member names."""
    prefix = f"textrag-lab-v{version}"
    members = [path for path in sorted(project_root.rglob("*")) if should_include(project_root, path)]
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in members:
            relative = path.relative_to(project_root)
            archive.write(path, f"{prefix}/{relative.as_posix()}")
    return [f"{prefix}/{path.relative_to(project_root).as_posix()}" for path in members]


def write_checksums(path: Path, artifact_paths: tuple[Path, ...], base_dir: Path) -> None:
    lines = []
    for artifact_path in artifact_paths:
        if artifact_path.exists():
            lines.append(f"{sha256_file(artifact_path)}  {artifact_path.relative_to(base_dir).as_posix()}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def should_include(project_root: Path, path: Path) -> bool:
    if path.is_dir():
        return False
    try:
        relative = path.relative_to(project_root)
    except ValueError:
        return False
    parts = set(relative.parts)
    if relative.parts[0] == "configs" and path.name.endswith(" copy.yaml"):
        return False
    if parts & EXCLUDED_DIR_NAMES:
        return False
    if relative.parts and relative.parts[0] in EXCLUDED_TOP_LEVEL_DIRS:
        return False
    if any(part.endswith(".egg-info") for part in relative.parts):
        return False
    name = path.name
    if name in EXCLUDED_FILENAMES or name in EXCLUDED_SECRET_NAMES:
        return False
    if name.startswith("coverage-") and name.endswith(".xml"):
        return False
    if name.startswith(".env.") and name != ".env.example":
        return False
    if path.suffix in EXCLUDED_SUFFIXES or path.suffix in EXCLUDED_SECRET_SUFFIXES:
        return False
    if relative.match("*.zip") or relative.match("*.tar.gz"):
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
