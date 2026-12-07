#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v caffeinate >/dev/null 2>&1; then
  echo "caffeinate is not available. This helper is intended for macOS." >&2
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "Missing .venv/bin/python. Run the project installer first." >&2
  exit 1
fi

echo "Starting TextRAG-Lab with macOS sleep prevention enabled."
echo "Keep this terminal open while long experiments are running."
exec caffeinate -dimsu .venv/bin/python -m streamlit run app.py
