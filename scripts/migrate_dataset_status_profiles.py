"""Migrate legacy flat dataset status files to profile-based status files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from textrag_lab.datasets.status import normalize_status, save_dataset_status  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", default=str(PROJECT_ROOT / "datasets"))
    parser.add_argument("--yes", action="store_true", help="Write migrated files.")
    args = parser.parse_args()

    datasets_dir = Path(args.datasets_dir)
    migrated = 0
    for status_path in sorted(datasets_dir.glob("*/status.json")):
        data = load_json(status_path)
        if not data or isinstance(data.get("profiles"), dict):
            continue
        status = normalize_status(data, status_path, status_path.parent.name)
        migrated += 1
        print(f"{status_path}: legacy -> profiles (active={status['active_profile']})")
        if args.yes:
            save_dataset_status(status_path, status)

    if migrated == 0:
        print("No legacy status files found.")
    elif not args.yes:
        print("Dry run only. Re-run with --yes to write migrated status files.")
    return 0


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


if __name__ == "__main__":
    raise SystemExit(main())
