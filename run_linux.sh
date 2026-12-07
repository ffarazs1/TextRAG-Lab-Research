#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

if [ -f ".venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
  PYTHON_CMD=".venv/bin/python"
else
  PYTHON_CMD="python"
fi

if [ "${1:-}" = "--help" ]; then
  "$PYTHON_CMD" -m streamlit run --help
  exit $?
fi

"$PYTHON_CMD" -m streamlit run app.py "$@"
