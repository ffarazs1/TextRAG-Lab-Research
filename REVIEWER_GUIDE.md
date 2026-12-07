# Reviewer verification

Extract the software archive as `public-source/` and evidence archive as `research-evidence/` into the same parent directory. Run these commands from `public-source/`. Python 3.12 is supported.

## A — Installation and software validation

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock-py312.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest
cffconvert --validate -i CITATION.cff
python scripts/validate_citation_cff.py CITATION.cff
```

Registry resources ship with the wheel. Three cached-neural tests may skip; offline validation does not download models. Use `scripts/validate_installed_release.py --workspace ../installed-review-check` from outside the source directory with the installed interpreter and isolated mode (`python -I`).

## B — Offline deterministic replay and recovery

```bash
python scripts/reproducibility_demo.py --output-dir ../reviewer-demo
```

The existing deterministic workflow prepares five synthetic questions, runs BM25/Mock, replays the manifest and exercises pause/resume. Inspect `../reviewer-demo/demonstration.json` and its `acceptance_passed` field, plus the saved replay reports. Ordered IDs, retrieved evidence, predictions and metrics must agree. No real model calls are needed.

## C — Statistics without inference

```bash
python scripts/verify_iet_statistics.py ../research-evidence/controlled-study/statistics --output ../reviewer-statistics.json
```

Use a new output filename. This independently verifies ten contrasts, 3,000 paired IDs each, means, tied ranks, signed rank-biserial effects, two-sided Wilcoxon, five-test Holm families per dataset, and 10,000 paired bootstrap resamples with seed 20250806. Ordered inputs contain query IDs, Token F1 and Recall@5 only.

## D — Full controlled-study re-execution (not run in this release validation)

Obtain SQuAD validation and HotpotQA distractor development data from their official sources under the stated terms. Obtain Llama 3.1 8B through an authorized distribution; the study used Ollama 0.40.16 and digest `46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e`. Embedding revision is `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; reranker revision is `233902d25c440f23af6f7d6e94d2946bac0bee0a` for `cross-encoder/ms-marco-MiniLM-L-6-v2`.

The reference frozen plan and sanitized manifests in the evidence archive contain exact experiment configs, ordered query IDs, dataset/chunk/index hashes and environment versions. Follow the unchanged scripts' `--help` for dataset preparation, chunking/index building and `prepare_study_reproduction.py`. Build a new local plan with real asset locations and newly verified checksums. Use `run_frozen_study.py --validate-only` before `--execute-study`; preserve one batch ID. The frozen batch runner resumes saved run identities and query records when reinvoked with the same plan/batch. Single-run pause/resume uses the public runner control callback demonstrated at Level B; the frozen batch CLI does not expose the private machine launcher's pause command. Do not use a force kill as normal pause.

Full-study portability remains conditional on obtaining exact third-party assets, reproducing preparation/index identities, and creating a locally valid plan. The reference redacted plan is not directly executable. Exact historical re-execution is blocked by unknown historical provenance. A future controlled study must identify its own source Git commit and plan; the original private Git SHA is provenance, not a prerequisite falsely supplied by the public repository.

Observed official execution accumulated about 32 active hours; the bounded 22-call pilot measured about 1.53 GiB Python-worker peak RSS excluding model/GPU memory, with one Ollama observation around 5.28 GB model VRAM. These observations are not minimum hardware specifications or runtime guarantees. Final saved-record validation uses `validate_completed_study.py`; statistics/export scripts reuse persisted outputs. Raw dataset text, model weights, questions, reference answers and generated answers are withheld; legally permissible reviewer access would require a separate author-arranged mechanism, which is not currently provisioned.
