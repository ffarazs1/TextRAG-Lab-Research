#!/usr/bin/env python3
"""Write SHA256 checksums for release artifacts in a directory."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


ARTIFACT_SUFFIXES = (".zip", ".tar.gz", ".whl")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_dir", type=Path, nargs="?", default=Path("dist"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    artifact_dir = args.artifact_dir.resolve()
    output = args.output or artifact_dir / "SHA256SUMS"
    artifacts = sorted(path for path in artifact_dir.iterdir() if is_release_artifact(path))
    lines = [f"{sha256_file(path)}  {path.name}" for path in artifacts]
    output.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"Wrote {output}")
    for line in lines:
        print(line)
    return 0


def is_release_artifact(path: Path) -> bool:
    if not path.is_file():
        return False
    name = path.name
    return any(name.endswith(suffix) for suffix in ARTIFACT_SUFFIXES)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
