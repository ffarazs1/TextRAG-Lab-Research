#!/usr/bin/env python3
"""Inspect archive bytes without extraction, deserialization, or execution."""
import argparse
import hashlib
import json
import re
import tarfile
import zipfile
from pathlib import Path

TOKEN = re.compile(r"(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)")
PRIVATE_PATH = re.compile(r"/(?:Users|home|private/tmp|tmp|var/folders)/[^\s\"<>]+")
CREDENTIAL_URL = re.compile(r"https?://[^\s/:@]+:[^\s/@]+@")


def inspect(path: Path) -> dict:
    rows = []
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None
            entries = [(name, archive.read(name)) for name in archive.namelist() if not name.endswith("/")]
    else:
        with tarfile.open(path) as archive:
            entries = [(member.name, archive.extractfile(member).read()) for member in archive.getmembers() if member.isfile()]
    for name, content in entries:
        parts = Path(name).parts
        findings = []
        if any(part in {".venv", "__pycache__", ".pytest_cache"} for part in parts):
            findings.append("UNNECESSARY CACHE OR ENVIRONMENT")
        if Path(name).name in {".env", ".env.local", ".DS_Store", "user_settings.yaml"} or name.endswith((".pem", ".key")):
            findings.append("LOCAL OR SECRET FILE")
        if name.endswith((".pkl", ".pickle")):
            findings.append("PICKLE: executable when deserialized; trust and checksum required")
        if len(content) > 10 * 1024 * 1024:
            findings.append("LARGE FILE >10MiB")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = ""
        token_hits = len(TOKEN.findall(text)) + len(CREDENTIAL_URL.findall(text))
        if token_hits:
            findings.append("CREDENTIAL PATTERN: synthetic fixture review" if "/tests/" in name or "/scripts/smoke_test_" in name else "CREDENTIAL PATTERN: manual review required")
        absolute_paths = len(PRIVATE_PATH.findall(text))
        if absolute_paths:
            findings.append("ABSOLUTE MACHINE PATHS: privacy/portability review")
        if findings:
            rows.append({"member": name, "bytes": len(content), "findings": findings,
                         "credential_pattern_count": token_hits, "absolute_path_occurrences": absolute_paths})
    return {"archive": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "archive_integrity": "PASS", "member_count": len(entries), "findings": rows,
        "scope": "Pattern audit, not an exhaustive secret detector. No sensitive matched values emitted; no files executed/deserialized."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x") as file:
        json.dump({"archives": [inspect(path) for path in args.archives]}, file, indent=2)
