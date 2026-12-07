"""Copy or move legacy shared processed files into an explicit profile directory.

Legacy TextRAG-Lab builds wrote files under datasets/<dataset_id>/processed.
This helper does not guess whether those files are demo, mini, small, or full.
By default it copies them into datasets/<dataset_id>/unknown/processed.
Use --mode only when you have verified what profile the legacy files represent.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from textrag_lab.datasets.status import (
    legacy_processed_paths,
    processed_paths_for_mode,
    update_dataset_status,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--dataset", required=True, help="Dataset id, for example openbookqa.")
    parser.add_argument(
        "--mode",
        default="unknown",
        help="Destination profile. Defaults to unknown; set demo/mini/small/full only after manual verification.",
    )
    parser.add_argument("--move", action="store_true", help="Move legacy files instead of copying them.")
    args = parser.parse_args()

    datasets_dir = args.project_root / "datasets"
    source_paths = legacy_processed_paths(datasets_dir, args.dataset)
    missing = [str(path) for path in source_paths.values() if not path.exists()]
    if missing:
        print("No complete legacy processed set found. Missing:")
        for path in missing:
            print(f"  - {path}")
        return 1

    destination_paths = processed_paths_for_mode(datasets_dir, args.dataset, args.mode)
    destination_paths["corpus"].parent.mkdir(parents=True, exist_ok=True)
    action = shutil.move if args.move else shutil.copy2
    for key, source_path in source_paths.items():
        action(source_path, destination_paths[key])

    update_dataset_status(
        datasets_dir,
        args.dataset,
        mode=args.mode,
        downloaded=True,
        processed=True,
    )
    verb = "Moved" if args.move else "Copied"
    print(f"{verb} legacy processed files for {args.dataset} into profile {args.mode}:")
    print(f"  {destination_paths['corpus'].parent}")
    if args.mode != "unknown":
        print("Note: this profile assignment was explicit; TextRAG-Lab never infers it automatically.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
