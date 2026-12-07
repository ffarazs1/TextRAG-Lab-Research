"""Compatibility wrapper for preparing all implemented dataset assets."""

from __future__ import annotations

import sys

from prepare_datasets import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--datasets", "all", *sys.argv[1:]]
    raise SystemExit(main())
