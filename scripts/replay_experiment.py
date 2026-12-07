#!/usr/bin/env python3
"""Validate or execute a saved run; never prepare/substitute missing assets."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from textrag_lab.core.replay import replay_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True, help="Must not already exist")
    parser.add_argument("--execute", action="store_true", help="Call configured provider; may incur cost")
    parser.add_argument("--absolute-tolerance", type=float, default=1e-12)
    args = parser.parse_args()
    report = replay_manifest(args.manifest, args.project_root, args.output_dir, execute=args.execute, tolerance=args.absolute_tolerance)
    print(json.dumps({k: report[k] for k in ("status", "original_run_id", "replay_run_id", "reason")}))
    return 0 if report["status"] in {"VALIDATED", "PASS", "OBSERVED_AGREEMENT", "OBSERVED_DIFFERENCES"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
