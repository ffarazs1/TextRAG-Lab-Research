# Reproducible Environments

TextRAG-Lab records run-level reproducibility metadata in each `runs/<run_id>/run_manifest.json`. For software release reproducibility, keep both dependency files:

- `requirements.txt`: broad supported dependency ranges for normal installation and CI.
- `requirements-lock-py312.txt`: pinned direct dependency versions for the Python 3.12 release environment.
- `requirements-lock.txt`: alias for the supported release lock.

## Create a Fresh Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock-py312.txt
python -m pip check
```

On Windows, activate the environment with:

```bat
.\.venv\Scripts\activate
```

## Export the Exact Active Environment

Before publishing a tagged release, export the full environment actually used for validation:

```bash
python -m pip freeze --all > environment-freeze.txt
python -VV > environment-python.txt
python - <<'PY' > environment-platform.txt
import platform
print(platform.platform())
print(platform.machine())
print(platform.processor())
PY
```

Attach those generated files to the GitHub release or archive record if you need exact environment reconstruction. They are generated publication artifacts and are intentionally ignored by git.

## Zenodo

Do not invent a DOI in source files. To obtain one later, connect the GitHub repository to Zenodo, publish a tagged GitHub release, and then update citation metadata with the DOI Zenodo assigns.
## Reviewer validation and manifest replay

The  defines exact artifact and query identity, measured deterministic execution, and contingent real-provider replay. See the reviewer evidence package (historical reference omitted from this publication candidate) for actual test/coverage results and limits.

Validate a saved manifest without inference:

```bash
python scripts/replay_experiment.py runs/RUN_ID/run_manifest.json --project-root . --output-dir /tmp/new-replay-preflight
```

Add `--execute` and use a new output directory to execute the configured run. No missing assets are rebuilt or replaced. A small real BM25/Mock demonstration is available with `python scripts/reproducibility_demo.py --output-dir /tmp/new-demo`. The full-study procedure (historical reference omitted from this publication candidate) prepares the ten frozen runs and requires a separate explicit inference command. Historical provenance gaps remain visible.
