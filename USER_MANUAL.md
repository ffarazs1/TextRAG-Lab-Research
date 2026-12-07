# TextRAG-Lab User Manual

TextRAG-Lab is a local Streamlit application for preparing text-only datasets, building retrieval assets, running RAG experiments, evaluating results, and exporting run artifacts.

The app is designed for small local experiments and teaching workflows. Large datasets are not bundled. `ToyRAG-Demo` is the built-in local demo; dataset adapters are prepared on demand.

## 1. Install and Run

Open a terminal in the project root.

Windows:

```bat
install_windows.bat
run_windows.bat
```

Linux or macOS:

```bash
bash install_linux.sh
bash run_linux.sh
```

Manual Windows run command:

```bat
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app usually opens at:

```text
http://localhost:8501
```

Optional generator setup:

1. Copy `.env.example` to `.env` and set only the provider credentials you use: `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY`, or `CUSTOM_GENERATOR_API_KEY`.
2. For Ollama, start Ollama locally and pull the model you want to use, for example `ollama pull llama3.1`.
3. If your Ollama server is not at `http://localhost:11434`, set `OLLAMA_BASE_URL=...`.
4. Restart the app after changing `.env`.

Do not commit `.env`. If an API key is exposed in a screenshot, chat, or log, rotate it.

`scipy` is listed in `requirements.txt` for paired statistical tests. If an older environment does not have SciPy installed, TextRAG-Lab still renders comparison tables and reports the statistical test as unavailable instead of fabricating p-values.

### Local Tests and CI

The automated test suite uses tiny local fixtures only. It does not download large datasets or call external generator/embedding models.

Run the same core checks locally from the project root:

```bash
python -m compileall app.py src scripts tests
coverage run -m pytest
coverage report --fail-under=15
coverage xml -o coverage-whole.xml
coverage report --include="src/textrag_lab/core/*,src/textrag_lab/datasets/status.py,src/textrag_lab/datasets/validity.py,src/textrag_lab/datasets/toyrag_demo.py,src/textrag_lab/evaluation/*,src/textrag_lab/reporting/*,scripts/audit_dataset_validity.py,scripts/backfill_dataset_validity.py,scripts/build_release_archive.py,scripts/validate_citation_cff.py,scripts/write_release_checksums.py" --fail-under=40
coverage xml --include="src/textrag_lab/core/*,src/textrag_lab/datasets/status.py,src/textrag_lab/datasets/validity.py,src/textrag_lab/datasets/toyrag_demo.py,src/textrag_lab/evaluation/*,src/textrag_lab/reporting/*,scripts/audit_dataset_validity.py,scripts/backfill_dataset_validity.py,scripts/build_release_archive.py,scripts/validate_citation_cff.py,scripts/write_release_checksums.py" -o coverage-core.xml
cffconvert --validate -i CITATION.cff
python scripts/validate_citation_cff.py CITATION.cff
```

`pytest.ini` sets `tests/` as the test root and adds `src/` to the Python path. `.coveragerc` measures branch coverage for the whole project and excludes only tests, generated build/archive output, virtual environments, and cache/output directories. The release gate reports whole-project coverage with an initial low threshold and separately reports release-critical core coverage with a fail-under threshold of 40. The core report is an additional focused gate; it does not hide untested UI, technique, retrieval, generation, dataset, security, GraphRAG, or RAPTOR modules from the whole-project report.

The citable release gate supports Python 3.12. GitHub Actions installs `requirements-lock-py312.txt`, runs `python -m pip check`, compiles `app.py`, `src`, `scripts`, and `tests`, validates `CITATION.cff` with `cffconvert` against the official CFF 1.2.0 schema plus supplemental local checks, runs the pytest suite under coverage, uploads both whole-project and release-critical core coverage XML reports, runs a tiny fixture-based dataset validity audit, builds and inspects the source release archive, builds wheel and sdist artifacts, tests wheel installation in a clean Python 3.12 virtual environment, writes SHA256 checksums, and uploads coverage/checksum artifacts. CI fails on dependency installation, dependency consistency, compilation, citation metadata errors, audit errors, archive inspection, package build, clean install, test, or coverage-threshold errors.

Dataset validity auditing is protocol-aware. For official corpora such as SQuAD and HotpotQA, answer text inside qrel-positive evidence is expected and is reported as overlap statistics rather than leakage. Natural answer occurrences in unrelated official documents and repeated official question or document text are warnings/statistics unless they reveal structural corruption. Hard audit errors remain duplicate query IDs, duplicate document IDs, duplicate qrel pairs, invalid qrels, split mixing, missing required metadata, exact duplicate complete evaluation records, exact duplicate complete corpus records under different IDs, and prohibited answer/question copying in derived or synthetic corpora.

Duplicate-content handling uses a deterministic content-equivalence policy named `sha256_normalized_document_text_v1`: Unicode NFKC normalization, case folding, leading/trailing trim, and whitespace collapse, followed by SHA256. It does not perform paraphrase matching and does not delete punctuation. Official document IDs, titles, text, and metadata remain unchanged in prepared `corpus.jsonl` and `qrels.tsv`; rebuilt chunk artifacts add `content_id`.

Document-level retrieval metrics are content-equivalence-aware by default. Retrieved document IDs and qrel-positive document IDs are mapped to content IDs, repeated retrieved content IDs are collapsed at the highest-ranked occurrence, and Recall, Precision, Hit Rate, MRR, MAP, and nDCG are computed on that deduplicated content ranking. Saved query-level output keeps the original retrieved document ID, original rank, and content ID. Runs also save `raw_*` retrieval metrics and raw/content-deduplicated retrieval counts.

### Release Metadata and Archives

The package version is exposed as `textrag_lab.__version__` and shown in the Streamlit sidebar. Release metadata lives in:

- `pyproject.toml`
- `LICENSE`
- `CITATION.cff`
- `CHANGELOG.md`
- `RELEASE_CHECKLIST.md`
- `REPRODUCIBILITY.md`
- `requirements-lock.txt`
- `requirements-lock-py312.txt`

Build and inspect a clean release source archive with:

```bash
python scripts/build_release_archive.py --inspect
python scripts/write_release_checksums.py dist
```

The archive is written to `dist/` and excludes generated datasets, chunks, indexes, runs, local plugins, caches, virtual environments, secrets, coverage files, and generated publication artifacts.

Use `requirements-lock-py312.txt` for pinned Python 3.12 direct dependency versions. `requirements-lock.txt` is an alias for the supported release runtime. For an exact release environment export, run:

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

Do not invent a DOI. To obtain one later, archive a tagged GitHub release with Zenodo and then update `CITATION.cff` with the DOI Zenodo assigns.

## 2. Main Pages

The sidebar contains:

- `Run Experiment`
- `Technique Library`
- `Benchmark Library`
- `Dataset Manager`
- `Results`
- `Leaderboard`
- `Comparison`
- `Custom Technique Upload`
- `Settings`

## 3. Runtime Folders

Generated assets are stored locally:

```text
datasets/   Prepared datasets and status.json files
chunks/     Chunked corpus JSONL files
indexes/    BM25 and FAISS indexes
runs/       Experiment outputs
plugins/    Custom technique plugins
```

Registry metadata lives in:

```text
registry/
  datasets.yaml
  techniques.yaml
  benchmarks.yaml
  metrics.yaml
  models.yaml
  embeddings.yaml
  rerankers.yaml
```

## 4. Run Experiment

Use `Run Experiment` for normal work.

Recommended first run:

1. Select `ToyRAG-Demo`.
2. Select `BM25-RAG`.
3. Select `QA Benchmark` or keep the default benchmark.
4. Keep generator as `mock`.
5. Click `Prepare Missing Assets` if readiness reports missing files.
6. Click `Run Experiment`.

The page has these sections:

- Dataset and Benchmark
- RAG Technique
- Retrieval Configuration
- Generator Configuration
- Run Settings
- Simulation Configuration
- Readiness Check
- Run Button
- Results Preview

Generator Configuration supports Ollama, OpenAI, Google Gemini, Anthropic Claude, OpenRouter, Custom / OpenAI-compatible, and Mock. Choose a provider-specific preset or `Custom model ID...` and enter the exact model ID. Presets are conveniences only; provider/account availability is checked when the generator is tested or used.

API keys entered in the GUI are password fields held only in provider-keyed Streamlit session state. Switching providers does not reuse one provider's key for another provider. Keys are not written to simulation YAML, settings, experiment configuration, checkpoints, manifests, results, exports, or logs.

`Sample size` is an uncapped positive integer. If it is larger than the prepared `queries.jsonl` row count, the run evaluates all available questions. The page shows both the maximum available questions and the effective number that will run.

`Random seed` is saved in `config.yaml` and `run_manifest.json`, then applied to Python `random`, NumPy when installed, and supported optional libraries such as PyTorch. Use the same seed, dataset profile, fingerprints, and full configuration to reproduce run setup and query selection.

`deduplicate_evaluation_queries` is an optional publication setting for simulation YAML. It is `false` for ordinary runs. When set to `true`, TextRAG-Lab removes only exact-equivalent evaluation queries from the selected sample: the normalized question, normalized reference answer, and relevant content-ID set must all match. The run manifest records each excluded query ID and its retained representative.

Long runs can be paused, resumed, or stopped from the Run Button section. Pause and stop are checked between questions, so a slow retrieval or generation call finishes before the control takes effect. If the running browser tab is busy, open the app in another tab and use the same controls there.

Pause is durable. When you click `Pause current experiment`, TextRAG-Lab records the request, finishes the current question, writes that question's predictions, retrieved contexts, per-query metrics, and checkpoint, marks the run `paused`, and returns control to Streamlit. You can then close the browser, stop Streamlit, or shut down the machine. Later, restart the app, open `Run Experiment`, expand `Resume experiment`, select the specific run or batch checkpoint, review the persisted details, and click `Resume selected`.

Single-run checkpoints are saved at:

```text
runs/<run_id>/checkpoint.json
```

Uploaded batch checkpoints are saved at:

```text
runs/batches/<batch_id>/batch_checkpoint.json
```

The run checkpoint stores the frozen experiment configuration, config fingerprint, dataset/query/corpus/qrels fingerprints, chunk and index fingerprints when available, generator/model settings, embedding and reranker settings, random seed, prompt template version, exact ordered selected query IDs, completed query IDs, status, timestamps, resume history, and repository state. It does not store API keys or secrets.

Resume uses the persisted ordered query ID list. It does not resample from `sample_size` and `random_seed`, so a resumed run evaluates the same query set as the uninterrupted run. Already completed query IDs are skipped, and output JSONL files are de-duplicated by `query_id` so a crash after writing a result but before updating the checkpoint does not create duplicate final rows. Provider, exact model ID, base URL, and API style are frozen in the checkpoint; an unsafe provider/model change is blocked. Hosted runs may require the appropriate temporary key to be entered again after restarting Streamlit.

Uploaded simulation batches resume from the selected batch checkpoint, preserve the original batch ID, batch name, and simulation names, complete the current paused/interrupted simulation first, then continue later simulations in order. The `Stop current experiment` control also finishes the current question and preserves partial outputs, but marks the run or batch `stopped`; stopped checkpoints are kept for inspection and are not shown in the normal resumable list. Unexpected stale `running` or `pause_requested` run checkpoints are shown as `interrupted` and can be resumed from the last committed question.

Results, Leaderboard, Comparison, and paper exports read checkpoint status. Paused, stopped, failed, interrupted, and otherwise partial runs are not treated as publication-complete. Completed resumed runs write the normal final artifacts plus `run_manifest.json` resume metadata, including `was_resumed`, `resume_count`, `resume_timestamps`, `initial_started_at`, and `completed_at`.

### Simulation Configuration Import and Export

Use `Simulation Configuration` on `Run Experiment` to save and reuse run setups.

- `Download current YAML` exports the exact configuration currently shown on the page.
- `Download batch template` exports the current configuration plus editable example Dense and Hybrid variants.
- `Upload simulation configuration` accepts `.yaml`, `.yml`, or `.json`.
- `Run uploaded simulations` runs every uploaded simulation sequentially with the same pause, resume, and stop controls.

Uploaded files can contain one config, a list of configs, or a mapping with `simulations`.

```yaml
schema_version: 1
simulations:
  - name: openbookqa_no_rag_full
    config:
      dataset_id: openbookqa
      dataset_mode: full
      technique_id: No-RAG
      benchmark_ids:
        - QA Benchmark
        - Answer accuracy
        - MCQ Benchmark
        - Latency
      generator_mode: ollama
      generator_model: llama3
      sample_size: full
      temperature: 0.0
      max_tokens: 256
      chunk_size: 300
      overlap: 50
      top_k: 5
      random_seed: 20250806
      prompt_template_version: textrag_lab_prompt_v1
      deduplicate_evaluation_queries: false
  - name: openbookqa_bm25_full
    config:
      technique_id: BM25-RAG
      retriever_type: bm25
```

Each uploaded simulation starts from the current on-screen configuration, then applies the uploaded fields. This means short entries can override only the fields that change. Use `sample_size: full` or `sample_size: all` to evaluate every prepared query. Downloaded templates do not include API keys, and uploads containing `api_key` are rejected. Use the selected provider's environment variable or its temporary GUI password field.

Provider examples for uploaded YAML:

```yaml
# Direct hosted provider
generator_mode: openai       # also: gemini, anthropic, openrouter
generator_model: exact-model-id

# Local Ollama
generator_mode: ollama
generator_model: llama3.1:8b
generator_base_url: http://localhost:11434

# Custom OpenAI-compatible server
generator_mode: custom
generator_model: my-model
generator_base_url: http://localhost:1234/v1
generator_api_style: openai_chat_completions
```

### IET Software Streamlit Batches

The IET Software study batch files are Streamlit-uploadable YAML files:

- `configs/iet_software_streamlit_pilot_batch.yaml`
- `configs/iet_software_streamlit_full_batch.yaml`

Before running them:

1. Prepare SQuAD and HotpotQA with `dataset_mode: full`.
2. Build chunks for both full profiles with chunk size `512` and overlap `64`.
3. Build BM25 and FAISS indexes for those chunks using `sentence-transformers/all-MiniLM-L6-v2`.
4. Start Ollama and confirm `llama3.1:8b` is available locally.
5. Open `Run Experiment`.
6. In `Simulation Configuration`, upload `configs/iet_software_streamlit_pilot_batch.yaml`.
7. Confirm every readiness row is `Ready` or `Not required`.
8. Click `Run uploaded simulations`.
9. Run `configs/iet_software_streamlit_full_batch.yaml` only after the pilot batch succeeds.

### Advanced Mode

`Advanced mode` keeps compatibility warnings advisory. It does not bypass missing assets or unimplemented built-in techniques.

The app blocks a run when:

- required dataset files, chunks, or indexes are missing
- the selected built-in technique is not implemented
- generator requirements are not met

The app warns, but does not necessarily block, when:

- the selected technique is not recommended for the dataset
- the selected benchmark is not ideal for the dataset task type
- a selected model/reranker is cataloged but not implemented

### Prepare Missing Assets

`Prepare Missing Assets` creates only what the selected run needs:

- prepares the dataset if missing
- creates chunks if missing
- builds BM25 index if required
- builds FAISS index if required

Existing chunks and indexes are reused. Advanced preparation controls remain in `Dataset Manager`.

## 5. Datasets

Implemented datasets currently include:

- `ToyRAG-Demo`
- `SQuAD`
- `NQ-Open`
- `TriviaQA`
- `KILT`
- `HotpotQA`
- `2WikiMultiHopQA`
- `MuSiQue`
- `OpenBookQA`
- `ARC-Easy`
- `ARC-Challenge`
- `SciQ`
- `MedMCQA`
- `BioASQ`
- `MedQA`
- `SciFact`
- `FEVER`
- `RAGTruth`
- `LegalBench-RAG`
- `CUAD`
- `ContractNLI`
- `QASPER`
- `NarrativeQA`
- `GovReport`
- `PubMedQA`
- `BEIR-NFCorpus`
- `BEIR-FiQA`
- `BEIR-ArguAna`
- `BEIR-TREC-COVID`

Most implemented adapters support profile modes: `demo` = 20 examples, `mini` = 100, `small` = 500, and `full` = all available rows. Demo, mini, and small profiles use deterministic seeded sampling where the adapter can sample rows locally. Adapters now keep one explicit evaluation split per prepared profile and record dataset-validity metadata with the prepared status and with every run.

Prepared dataset metadata includes `evaluation_split`, `corpus_type` (`official`, `derived`, or `synthetic`), `source_dataset`, `source_revision` when available, `sampling_method`, `random_seed`, `leakage_status`, `validation_status` when applicable, and `publication_valid`.

For datasets without an official standalone retrieval corpus, TextRAG-Lab must not place reference answers, correct choices, exact answer-choice text, or exact evaluation questions into retrieval documents. These adapters are marked `derived` or `synthetic` and are not standard benchmark reproductions.

The dataset registry may also list coming-soon text-only dataset adapters beyond the implemented set.

On `Run Experiment`, implemented datasets are shown by default. Enable `Show coming soon datasets` to browse catalog-only datasets. Coming-soon datasets cannot be prepared or run until their converters are implemented.

### OpenBookQA and MCQ Format

`OpenBookQA` supports multiple-choice fields:

```json
{
  "id": "query id",
  "query_id": "query id",
  "question": "question text",
  "choices": {"A": "option text", "B": "option text"},
  "correct_answer": "A",
  "reference_answer": "option text"
}
```

Older local OpenBookQA files are migrated from local corpus and qrels when possible.

`ARC-Easy` and `ARC-Challenge` use the same MCQ query fields and add metadata for the ARC configuration, source split, source id, and `multiple_choice_qa` task type. Their preparation modes are `demo` (20 questions), `mini` (100), `small` (500), and `full` (all available rows). ARC profiles use the validation split by default. Because ARC does not provide a standalone retrieval corpus, TextRAG-Lab writes synthetic placeholder retrieval documents that intentionally exclude the exact question, answer choices, and correct answer. ARC retrieval results from this adapter are not standard ARC benchmark reproductions.

`MedMCQA` uses the same MCQ query contract for medical multiple-choice QA. It supports `demo`, `mini`, `small`, and `full` profiles and builds a lightweight local medical context from the question, answer choices, explanation, subject, topic, and choice type fields.

`NQ-Open` supports open-domain QA profiles `demo`, `mini`, `small`, and `full` using the validation split by default. The adapter no longer creates answer-containing retrieval documents. Because NQ-Open does not provide an official retrieval corpus in this adapter, it writes synthetic placeholder retrieval documents that exclude the exact question and accepted reference answers. Retrieval metrics from this local corpus are not standard NQ-Open benchmark reproductions.

## 6. Dataset Manager

Use `Dataset Manager` for advanced asset preparation.

Features:

- filter dataset catalog by `implemented` or `coming soon`
- switch the status profile between `demo`, `mini`, `small`, and `full`
- prepare built-in datasets and dataset adapters
- preview corpus and query rows
- create chunks
- build BM25 indexes
- build FAISS dense indexes
- delete selected generated assets

Prepared datasets, chunks, and indexes are profile-specific. See `Dataset Profile Isolation and Publication Workflow` for the exact directory layout and reproducibility behavior.

### Batch Dataset Preparation Script

Use `scripts/prepare_datasets.py` to prepare datasets from the command line without opening the GUI. It can prepare/process datasets, create chunks, build BM25, build FAISS, and write build reports.

Prepare all implemented dataset adapters with the `mini` profile:

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets all --mode mini
```

On macOS/Linux:

```bash
.venv/bin/python scripts/prepare_datasets.py --datasets all --mode mini
```

Prepare one dataset:

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets squad --mode mini
```

Prepare all runnable datasets with the `full` profile:

```bash
.venv/bin/python scripts/prepare_datasets.py --datasets all --mode full
```

Full mode uses all available rows from each implemented adapter. It prints storage warnings for FAISS, but it runs unattended by default, so you can start the command and leave it running. Use `--confirm-full` only when you want interactive confirmation prompts.

Run full preparation in batches of five runnable datasets:

```bash
.venv/bin/python scripts/prepare_datasets.py --datasets all --mode full --batch-size 5 --batch-index 1
.venv/bin/python scripts/prepare_datasets.py --datasets all --mode full --batch-size 5 --batch-index 2
```

Increase `--batch-index` for the next batch. The command prints the total number of available batches.

Dry run:

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets all --mode mini --dry-run
```

Reports are written to `datasets/<dataset_id>/build_report_<mode>.json`, with `datasets/<dataset_id>/build_report.json` kept as the latest-run compatibility report. Global logs are written to `runs/dataset_preparation_logs/`.

### Dataset Validity Audit

Use `scripts/audit_dataset_validity.py` to audit prepared profile-specific datasets for publication risks:

```bash
python3 scripts/audit_dataset_validity.py --datasets all
```

The audit writes:

```text
runs/dataset_validity_audit.json
runs/dataset_validity_audit.csv
```

It reports split mixing, answer leakage, question-text leakage, missing source metadata, synthetic or derived corpus usage, duplicate queries/documents, invalid qrels, and publication-valid status. Legacy shared processed files under `datasets/<dataset_id>/processed/` are not treated as prepared profile data.

If prepared datasets were created before `dataset_validity` metadata existed, backfill status metadata from the implemented adapters without re-downloading or rebuilding dataset files:

```bash
python3 scripts/backfill_dataset_validity.py
```

The command updates empty `dataset_validity` blocks in existing prepared profiles and writes `runs/dataset_validity_backfill.json`. Backfilled metadata is conservative: it is marked `validation_status: backfilled_unverified`, `provisional_metadata: true`, and `publication_valid: false` until `scripts/audit_dataset_validity.py` audits the actual stored corpus, queries, and qrels with zero errors. Use `--dry-run` to preview changes and `--overwrite` only when intentionally replacing existing metadata.

To migrate older flat status files into profile-based status files:

```bat
.\.venv\Scripts\python.exe scripts\migrate_dataset_status_profiles.py --yes
```

## 7. Dataset Profile Isolation and Publication Workflow

TextRAG-Lab isolates dataset profiles so preparing one mode does not overwrite another mode or invalidate old runs.

Supported profile modes are:

- `demo`
- `mini`
- `small`
- `full`

Profile-specific processed datasets use:

```text
datasets/<dataset_id>/<mode>/processed/
  corpus.jsonl
  queries.jsonl
  qrels.tsv
```

Profile-specific chunks use:

```text
chunks/<dataset_id>/<mode>/
```

Profile-specific indexes and generated retrieval assets use:

```text
indexes/<dataset_id>/<mode>/
```

Each profile has separate prepared data and retrieval assets:

- `corpus.jsonl`
- `queries.jsonl`
- `qrels.tsv`
- chunks
- BM25 indexes
- FAISS indexes
- Text Graph assets where supported
- RAPTOR hierarchy assets where supported
- status entries and fingerprints for prepared data and generated assets

Dataset preparation status is stored in:

```text
datasets/<dataset_id>/status.json
```

The status file has a top-level `profiles` object with separate entries for `demo`, `mini`, `small`, and `full`. Preparing one mode updates only that profile. The Dataset Manager table reads the selected profile, so a dataset can show `demo` ready while `mini` or `full` are still missing.

Experiment readiness checks the explicitly selected `dataset_mode`. It does not use `active_profile` as a substitute. If `dataset_mode: full` is selected, readiness checks `datasets/<dataset_id>/full/processed/`, `chunks/<dataset_id>/full/`, and `indexes/<dataset_id>/full/`.

Each new run saves reproducibility metadata in `metrics.json`:

- `dataset_mode`
- `prepared_corpus_path`
- `prepared_queries_path`
- `prepared_qrels_path`
- `corpus_fingerprint`
- `queries_fingerprint`
- `qrels_fingerprint`
- `prepared_corpus_rows`
- `prepared_query_rows`
- `prepared_qrels_rows`
- `dataset_validity`
- `evaluation_split`
- `corpus_type`
- `source_dataset`
- `source_revision`
- `sampling_method`
- `random_seed`
- `leakage_status`
- `publication_valid`
- `prompt_template_version`
- requested query count
- evaluated query count
- available query count used for coverage

`Results` and `Leaderboard` use metadata saved with the run. Later preparation of `demo`, `mini`, `small`, or `full` does not change old run coverage for runs that saved prepared counts and fingerprints.

Each new run also writes:

```text
runs/<run_id>/run_manifest.json
```

The manifest records the random seed; Git commit SHA and dirty state; Python, platform, dependency, CPU/GPU/device details; dataset source, split, revision, paths, row counts, and fingerprints; selected query IDs and query-ID fingerprint; chunk/index artifact paths and fingerprints; generator provider/model/revision/digest when available; embedding and reranker model/package versions; prompt/template version; full experiment configuration; and start/end timestamps.

Old runs without `run_manifest.json` remain readable and are labeled `legacy_missing_manifest`. Runs with missing manifest fields are labeled incomplete and shown with warnings in Results, Leaderboard, Comparison, and paper exports.

Legacy shared processed files under:

```text
datasets/<dataset_id>/processed/
```

are treated as legacy data. TextRAG-Lab does not silently assign those files to `demo`, `mini`, `small`, or `full`. Readiness warns when legacy shared processed files exist but the selected `dataset_mode` is not prepared.

To copy or move legacy processed files into an explicit profile directory, use:

```bash
PYTHONPATH=src .venv/bin/python scripts/migrate_legacy_processed_profiles.py --dataset openbookqa
```

By default, this copies legacy files into `datasets/<dataset_id>/unknown/processed/`. Use `--mode demo`, `--mode mini`, `--mode small`, or `--mode full` only after manually verifying what the legacy files represent. Add `--move` to move instead of copy.

Prepare a demo profile:

```bash
.venv/bin/python scripts/prepare_datasets.py --datasets openbookqa --mode demo
```

Prepare a mini profile:

```bash
.venv/bin/python scripts/prepare_datasets.py --datasets openbookqa --mode mini
```

Prepare a full profile:

```bash
.venv/bin/python scripts/prepare_datasets.py --datasets openbookqa --mode full
```

Run an experiment against a specific profile from an uploaded simulation YAML:

```yaml
schema_version: 1
simulations:
  - name: openbookqa_bm25_demo
    config:
      dataset_id: openbookqa
      dataset_mode: demo
      technique_id: BM25-RAG
      benchmark_ids:
        - QA Benchmark
        - MCQ Benchmark
        - Answer accuracy
        - Latency
      generator_mode: mock
      generator_model: mock
      sample_size: full
      chunk_size: 300
      overlap: 50
      top_k: 5
      temperature: 0.0
      max_tokens: 256
  - name: openbookqa_bm25_mini
    config:
      dataset_mode: mini
  - name: openbookqa_bm25_full
    config:
      dataset_mode: full
      generator_mode: ollama
      generator_model: llama3.1:8b
```

## 8. Statistical Run Comparison

Use `Comparison` to select two or more saved runs for paper-facing comparison.

Rankings and win/loss counts respect metric direction:

- Higher is better for accuracy, quality, retrieval, coverage, confidence, and support metrics.
- Lower is better for latency, risk, error, failure, invalid-response, unsupported-answer, warning, cost, memory, token-count, duplicate, and similar burden metrics.

Pairwise statistical tests are run only when selected runs are comparable. TextRAG-Lab blocks paired tests across different datasets, dataset profiles, query sets, corpus/query/qrels fingerprints, generator modes/models, embedding models, rerankers, chunk sizes, overlaps, `top_k`, benchmark sets, benchmark metric sets, computed benchmark sets, or evaluated query counts. Non-comparable selections remain visible as exploratory rankings with warnings, but their pairwise statistical rows are marked non-comparable.

For comparable run pairs, TextRAG-Lab reports:

- paired sample count
- excluded unmatched query IDs
- direction-aware win/loss/tie counts
- direction-aware mean paired difference
- raw `A - B` metric difference
- paired effect size, Cohen's dz
- deterministic bootstrap 95% confidence interval
- Wilcoxon signed-rank p-value when SciPy is available
- Holm-adjusted p-values across multiple tested pairs/metrics

The Comparison page exposes a `Bootstrap seed` control. The selected seed is saved in comparison summaries and export artifacts so confidence intervals are reproducible.

### Publication Readiness Status

- Profile isolation: completed
- Existing runs created before isolation: legacy/provisional
- Dataset adapter leakage and split audit: implemented for prepared profile files
- NQ-Open answer-containing synthetic retrieval documents: fixed for newly prepared profiles
- ARC question-and-choice retrieval evidence: fixed for newly prepared profiles
- SQuAD evaluation split: validation split documented and used by the adapter
- Train/validation/test mixing in shared generic, NQ-Open, ARC, and MedMCQA adapters: fixed for newly prepared profiles
- Statistical/reproducibility audit: implemented for run comparisons
- Tests, CI, license, citation, and release packaging: implemented for source releases

Remaining limitations:

- Derived and synthetic corpora are useful for local RAG plumbing tests but must not be labeled as standard benchmark reproductions.
- Existing legacy shared processed files remain legacy/provisional until migrated or regenerated into an explicit profile.
- Adapters that depend on upstream HuggingFace datasets may still require manual source revision pinning for fully reproducible publication artifacts.
- `full` means all rows available from the adapter's selected split/source, not necessarily the official leaderboard protocol for every dataset.

### Instructions for Future Codex Sessions

- Read `USER_MANUAL.md` first.
- Preserve profile-specific paths.
- Never read or write shared processed paths.
- Never calculate historical run coverage from mutable current dataset files.
- Do not modify unrelated modules.

## 9. Techniques

Implemented built-in techniques include:

- `No-RAG`
- `BM25-RAG`
- `Dense-RAG`
- `Hybrid-RAG`
- `Rerank-RAG`
- `Multi-query RAG`
- `HyDE-RAG`
- `Compression RAG`
- `Iterative RAG`
- `Decomposition RAG`
- `Corrective RAG`
- `Verifier-guided RAG`
- `Self-RAG Style`
- `Confidence-aware RAG`
- `Text GraphRAG`
- `RAPTOR-style Hierarchical RAG`
- `Agentic Text-only RAG`

`Compression RAG` retrieves candidate chunks with BM25, dense, or hybrid retrieval, compresses the retrieved text, then sends the compressed context to the generator. Its Run Experiment controls include retrieval backend, compression mode, max context tokens, target compression ratio, and number of candidate chunks.

Compression modes:

- `extractive_sentence`: ranks sentences by lexical overlap with the question.
- `keyword_overlap`: prioritizes sentences with query keyword overlap.
- `top_sentences`: keeps early sentences from the retrieved ranking until the token budget is reached.

`Iterative RAG` runs multiple retrieval and refinement rounds before final answer generation. Its Run Experiment controls include retrieval backend, max iterations, top-k per iteration, query refinement mode, evidence merge mode, and final top-k.

Iterative query refinement modes:

- `generator_refine`: uses the selected generator to rewrite the retrieval query.
- `append_previous_answer`: appends the intermediate answer to the original question.
- `keyword_refine`: adds lightweight keywords from retrieved evidence.

`Decomposition RAG` breaks a complex question into retrieval-friendly sub-questions, retrieves evidence for each sub-question, merges the evidence, and then synthesizes a final answer. Its Run Experiment controls include retrieval backend, decomposition mode, max sub-questions, top-k per sub-question, evidence merge mode, and final top-k.

Decomposition modes:

- `generator_subquestions`: asks the selected generator for short sub-questions and falls back safely when parsing fails.
- `rule_based`: splits with simple cues such as and, compare, before, after, who, what, where, and when.
- `keyword_split`: creates retrieval queries from important keywords.

`Corrective RAG` retrieves initial evidence, checks whether that evidence looks sufficient, and then optionally corrects the retrieval query, falls back to hybrid retrieval, or abstains. Its Run Experiment controls include retrieval backend, evidence check mode, correction mode, max correction rounds, sufficiency threshold, top-k initial, and top-k corrected.

Evidence check modes:

- `lexical_overlap`: compares question keywords with retrieved chunks.
- `retrieval_score_threshold`: uses normalized retrieval scores.
- `generator_judge`: asks the selected generator whether the evidence is sufficient, falling back to lexical overlap if the judge call fails.

Correction modes:

- `rewrite_query`: rewrites the query with a generator when available, otherwise with lightweight keyword rules.
- `expand_query`: adds useful keywords from the question and retrieved chunks.
- `fallback_hybrid`: retries with hybrid retrieval and requires both BM25 and FAISS assets.
- `abstain_if_insufficient`: returns an explicit insufficient-evidence answer when evidence remains weak.

Corrective RAG reports evidence sufficiency rates, correction rate, abstention rate, correction rounds, and initial/final sufficiency scores.

`Verifier-guided RAG` retrieves evidence, generates an answer, then verifies whether the answer is supported by the retrieved evidence. This differs from `Corrective RAG`, which checks evidence before final answer generation. Its Run Experiment controls include retrieval backend, verifier mode, verification threshold, failure action, and max revision rounds. The rerank backend uses retrieved candidates plus a CrossEncoder reranker when available.

Verifier modes:

- `lexical_overlap`: compares answer keywords with retrieved chunks.
- `citation_overlap`: checks citation coverage and lexical overlap with cited chunks.
- `generator_verifier`: asks a real generator for a PASS/FAIL support judgment, falling back to lexical overlap if the call fails.
- `lightweight_claim_check`: splits the answer into simple claim-like sentences and checks each claim against retrieved evidence.

Failure actions:

- `revise_answer`: revises the answer using supported evidence. With the mock generator, this uses a deterministic lightweight fallback.
- `add_uncertainty_warning`: prepends an uncertainty warning.
- `abstain`: returns an insufficient verified evidence answer.
- `keep_with_warning`: keeps the answer and records that a warning was added.

Verifier-guided RAG reports initial/final verification pass rates, revision rate, abstention rate, initial/final verification scores, and lightweight claim support counts when available.

`Self-RAG Style` is a lightweight inference-time Retrieve-Generate-Critique workflow. It is not a full reproduction of trained Self-RAG. It decides whether retrieval is needed, retrieves evidence when needed, generates an answer, critiques whether the answer is supported, then revises, abstains, or adds a warning when support is weak. Its Run Experiment controls include retrieval backend, retrieval decision mode, critique mode, revision mode, max revision rounds, support threshold, top-k, and candidate count for rerank retrieval.

Self-RAG retrieval decision modes:

- `always_retrieve`: retrieves evidence for every question.
- `lexical_need`: retrieves for fact-seeking prompts and skips simple short non-factual prompts.
- `generator_decision`: asks the selected generator for `RETRIEVE` or `NO_RETRIEVE`, falling back to retrieval if the call fails.

Self-RAG critique modes:

- `lexical_overlap`: compares answer terms with retrieved evidence.
- `citation_overlap`: checks citation presence and overlap with cited or retrieved chunks.
- `lightweight_claim_check`: splits the answer into simple claim-like sentences and scores each claim with lexical overlap.
- `generator_critique`: asks a real generator for a `SUPPORTED` or `UNSUPPORTED` judgment, falling back to lexical overlap if the call fails.

Self-RAG revision modes:

- `revise_once`: revises one time when the initial critique fails.
- `revise_until_supported`: revises until support passes or the max revision rounds limit is reached.
- `abstain_if_unsupported`: returns an insufficient-evidence answer when the critique fails.
- `keep_with_warning`: keeps the answer and prepends a support warning.

Self-RAG Style reports retrieval/no-retrieval rates, initial/final critique pass rates, revision rate, abstention rate, warning rate, support scores, revision rounds, and lightweight supported/unsupported claim counts when available.

`Confidence-aware RAG` retrieves evidence, generates a draft answer, estimates confidence with lightweight inference-time signals, and then answers, warns, or abstains. It does not train or use a calibrated confidence model. Its Run Experiment controls include retrieval backend, confidence mode, abstention policy, confidence threshold, warning threshold, top-k, candidate count for rerank retrieval, and whether to include confidence in the answer.

Confidence modes:

- `retrieval_score`: combines normalized top retrieval score, mean top-k score, and top-score gap.
- `evidence_overlap`: checks how well question keywords are covered by retrieved evidence.
- `answer_support`: checks answer-term overlap with retrieved chunks.
- `combined`: combines retrieval score, evidence overlap, and answer support signals.

Abstention policies:

- `abstain_below_threshold`: abstains when confidence is below the confidence threshold.
- `warn_below_threshold`: prepends a low-confidence warning when confidence is below the warning threshold.
- `answer_with_confidence`: always answers and appends confidence score and explanation when enabled.
- `strict_abstention`: abstains unless confidence reaches the warning threshold.

Confidence-aware RAG reports average and median confidence, abstention rate, warning rate, answer/coverage rate, confidence component averages, and selective accuracy/risk diagnostics when reference answers are available.

`Text GraphRAG` builds a local text-only graph from chunks, terms, lightweight entity-like phrases, and chunk-to-chunk lexical similarity. At run time it retrieves seed chunks with BM25, dense, or hybrid retrieval, expands through graph neighbors, ranks the expanded context, then sends the selected evidence to the generator. Its Run Experiment controls include seed retrieval backend, seed top-k, graph expansion depth, max neighbors, graph node mode, graph scoring mode, final context k, max terms per chunk, and max chunk edges.

Text GraphRAG node modes:

- `chunk`: use only chunk nodes and chunk-to-chunk edges.
- `term`: use chunk, term, and entity-like phrase nodes.
- `combined`: use chunk, term, entity-like phrase, and lexical similarity edges.

Text GraphRAG scoring modes:

- `lexical`: rank final context by question/evidence lexical overlap.
- `graph`: rank by graph expansion score and graph distance.
- `combined`: combine seed retrieval score, graph score, graph distance, and lexical overlap.

Text GraphRAG requires a Text graph index in addition to the seed retrieval assets required by the selected backend. The Dataset Manager can build this index, or the dataset preparation script can build it with `--graph`. Text GraphRAG reports average seed chunks, graph-expanded chunks, final context chunks, expansion depth, graph node count, and graph edge count.

`RAPTOR-style Hierarchical RAG` is a lightweight text-only approximation of RAPTOR. It builds a local hierarchy over chunks: leaf chunk nodes, parent summary nodes, and optional root summary nodes. It does not require clustering libraries or an external graph database. Its Run Experiment controls include RAPTOR retrieval mode, grouping mode, summary mode, group size, max levels, summary top-k, leaf top-k, and final context k.

RAPTOR retrieval modes:

- `hierarchy_only`: retrieve summary/root nodes and use summary evidence directly.
- `leaf_first`: retrieve leaf chunks first, then add their parent summary nodes.
- `summary_first`: retrieve summary nodes first, then expand to child chunks.
- `combined`: retrieve both leaf chunks and summary nodes, then merge and deduplicate.

RAPTOR hierarchy build modes:

- `sequential_grouping`: group chunks in source order.
- `embedding_grouping`: currently falls back to sequential grouping when lightweight embedding grouping is unavailable.
- `extractive`: build summaries from high-overlap child sentences.
- `mock_summary`: build deterministic placeholder summaries for smoke tests.
- `generator_summary`: use the selected generator for summaries and fall back to extractive summaries if generation fails.

RAPTOR-style RAG requires a RAPTOR hierarchy asset. The Dataset Manager can build this hierarchy, or the dataset preparation script can build it with `--raptor`. RAPTOR reports selected summary nodes, selected leaf chunks, final evidence count, hierarchy node count, hierarchy edge count, and hierarchy levels.

`Agentic Text-only RAG` is a constrained local agentic baseline. It plans a small sequence of safe internal TextRAG-Lab tool calls, collects evidence, optionally compresses, verifies, or scores confidence, and then generates a final answer. It cannot browse the web, run shell commands, execute generated code, or call user plugins inside the agent loop.

Agentic Text-only RAG controls:

- `rule_based_plan`: deterministic planning from question cues.
- `generator_plan`: asks the selected generator for a restricted JSON plan and falls back to rule-based planning if validation fails.
- Default backend: `bm25`, `dense`, `hybrid`, or `rerank`.
- Optional tools: query rewrite, context compression, evidence verification, and confidence scoring.
- Stopping policy: stop after sufficient evidence, max steps, or confidence.

`Prompt-injection-resistant RAG` is a lightweight local security-aware baseline. It retrieves candidate evidence, scans each chunk for instruction-injection patterns, applies a selected defense, and places an explicit trust-boundary instruction before the final context. It supports BM25, dense, hybrid, and rerank retrieval.

Its controls include injection scan mode (`rule_based`, `keyword_pattern`, or `generator_judge`), defense action (`remove_suspicious_chunks`, `mask_suspicious_spans`, `downrank_suspicious_chunks`, or `keep_with_warning`), injection threshold, top-k, rerank candidate count, and optional security-report output. `generator_judge` requires any configured real generator provider and falls back to weighted local rules if the judge call fails. Other modes are fully local and use no moderation API.

Prompt-injection-resistant runs report suspicious chunk rate, average and maximum injection scores, removal rate, masking rate, security warning rate, and safe-context retention rate. These heuristics reduce exposure to common retrieved-text attacks but are not a formal security boundary and may miss obfuscation or flag benign security discussion.

`Poisoning-aware Source-trust RAG` is a lightweight local trust-aware baseline. It retrieves BM25, dense, hybrid, or reranked candidates and assigns run-local trust scores without permanently blacklisting documents. Trust modes use provenance metadata, lexical anomaly signals, cross-chunk consistency, or a weighted combination of all three.

Its controls include trust scoring mode (`metadata_trust`, `lexical_anomaly`, `consistency_check`, or `combined`), trust action (`downrank_low_trust`, `remove_low_trust`, or `keep_with_warning`), trust threshold, top-k, rerank candidate count, and optional trust-report output. Combined scoring weights metadata trust at 0.35, lexical quality at 0.30, and consistency at 0.35.

Source-trust runs report average trust, low-trust chunk rate, removal rate, trust warning rate, trusted-context retention, and component averages. These scores are local heuristics rather than verification of real-world source authority.

`Access-controlled Privacy-aware RAG` is a lightweight local privacy baseline. It applies simulated user roles, metadata ACLs, sensitivity labels, and regex-based redaction after retrieval but before generation. It does not connect to authentication or enterprise identity systems. Chunks without access metadata default to public and remain compatible with existing datasets.

Its controls include role (`public`, `student`, `researcher`, `instructor`, or `admin`), policy mode (`metadata_acl`, `sensitivity_label`, `keyword_redaction`, or `combined`), unauthorized action, sensitivity threshold, top-k, rerank candidate count, and optional privacy reporting. Unauthorized content is never passed to the generator; blocked audit records retain identifiers and reasons only.

Privacy-aware runs report blocked and allowed context rates, redaction rate, warning and abstention rates, redacted-span counts, and average allowed/blocked chunks. Local regexes detect email-like text, phone numbers, API-key-like strings, long identifiers, labeled patient/student/employee fields, and common sensitive phrases.

`Technique Library` shows the larger text-only RAG catalog, including implemented, experimental, coming-soon, and plugin-required techniques.

On `Run Experiment`, implemented techniques are shown by default. Enable `Show experimental and coming soon techniques` to browse catalog-only entries. Selecting a non-implemented built-in technique disables the run button and shows an explanation.

## 10. Models, Embeddings, and Rerankers

Run Experiment and Settings read options from registry files:

- `registry/models.yaml`
- `registry/embeddings.yaml`
- `registry/rerankers.yaml`

Generator providers include:

- `Ollama` (`ollama`): local Ollama chat API; no key is required for an ordinary local server. Configure `OLLAMA_BASE_URL` and optional `OLLAMA_API_KEY` when needed.
- `OpenAI` (`openai`): direct OpenAI Responses API using `OPENAI_API_KEY`. OpenAI traffic is not routed through OpenRouter.
- `Google Gemini` (`gemini`): direct Gemini `generateContent` API using `GEMINI_API_KEY`.
- `Anthropic Claude` (`anthropic`): direct Anthropic Messages API using `ANTHROPIC_API_KEY`. Claude traffic is not routed through OpenRouter.
- `OpenRouter` (`openrouter`): OpenRouter chat-completions API using `OPENROUTER_API_KEY`; arbitrary valid OpenRouter model IDs are accepted.
- `Custom / OpenAI-compatible` (`custom`): OpenAI Chat Completions-compatible servers with an explicit base URL, model ID, and optional `CUSTOM_GENERATOR_API_KEY`.
- `Mock` (`mock`): deterministic local placeholder generation for smoke tests and CI.

The provider IDs above are stable values used in `ExperimentConfig` and simulation YAML. Legacy values such as `OpenRouter` and `Ollama` remain accepted and are normalized internally.

The Model control filters a small preset catalog by provider and always includes `Custom model ID...`. The registry is not authoritative for external model availability; enter any exact model ID supported by your account or server. TextRAG-Lab saves the exact provider and model ID for reproducibility and keeps direct OpenAI distinct from an OpenAI model accessed through OpenRouter.

### Custom OpenAI-compatible Generator

Use Custom for local or institutional OpenAI-compatible services such as LM Studio, LocalAI, and vLLM. Configure the server's OpenAI-compatible `/v1` base URL, its exact model name, and `OpenAI Chat Completions` as the API style. Localhost and private-network HTTP URLs are allowed. API keys are optional, so unauthenticated local servers work.

Custom URLs must use `http://` or `https://` and cannot contain embedded usernames/passwords, query parameters, or fragments. This prevents credentials in URLs from entering saved configuration or publication artifacts.

### Generator Credentials and Health Tests

Supported environment variables are:

```text
OPENAI_API_KEY
GEMINI_API_KEY
ANTHROPIC_API_KEY
OPENROUTER_API_KEY
OLLAMA_BASE_URL
OLLAMA_API_KEY
CUSTOM_GENERATOR_API_KEY
```

GUI API keys are temporary and provider-specific. They are never saved to disk or included in YAML downloads. `Test Generator` constructs the provider through the same factory used by experiments and makes one short generation request. Ordinary Streamlit rerenders perform configuration and credential readiness checks without contacting remote endpoints. A resumed hosted-provider run may require its key to be entered again.

Run manifests record provider, exact model ID, sanitized non-default/custom base URL where relevant, API style where relevant, temperature, and maximum output tokens. They never record API keys, authorization headers, or secret URL parameters.

Embedding options include:

- `sentence-transformers/all-MiniLM-L6-v2`
- `sentence-transformers/all-mpnet-base-v2`
- `BAAI/bge-small-en-v1.5`
- `BAAI/bge-base-en-v1.5`
- `intfloat/e5-small-v2`
- `intfloat/e5-base-v2`

Reranker options include:

- `none`
- `cross-encoder/ms-marco-MiniLM-L-6-v2`
- cataloged BGE and LLM reranker options

Cataloged coming-soon local generators and rerankers are visible for planning, but they are not fully implemented unless marked implemented.

## 11. Benchmarks and Metrics

`Benchmark Library` shows benchmark protocols from `registry/benchmarks.yaml` and metric details from `registry/metrics.yaml`.

On `Run Experiment`, implemented benchmarks are shown by default. Enable `Show experimental and coming soon benchmarks` to browse catalog-only protocols. Coming-soon benchmarks return a clean not-implemented message rather than crashing.

Implemented benchmark routing currently supports:

- QA benchmark
- Retrieval benchmark
- Efficiency benchmark
- MCQ benchmark
- Lightweight faithfulness benchmark
- Compression benchmark

### QA Metrics

- `exact_match`
- `token_f1`
- `contains_answer`

### Retrieval Metrics

- `recall_at_k`
- `hit_at_k`
- `precision_at_k`
- `mrr`
- `ndcg`
- `map`

These use `qrels.tsv`. Missing qrels are handled gracefully with zero-valued retrieval metrics.

### Efficiency Metrics

- `total_latency_seconds`
- `average_latency_seconds`

### MCQ Metrics

The MCQ benchmark supports OpenBookQA style data:

- `mcq_accuracy`
- `invalid_response_rate`

The answer parser extracts option labels such as `A`, `B`, `C`, `D`, or matches option text.

### Faithfulness Proxy Metrics

The faithfulness benchmark is lightweight. It does not use NLI or entailment models.

The compression benchmark reports lightweight token reduction metrics: original context tokens, compressed context tokens, and compressed/original token ratio.

Iterative RAG runs also report optional metadata metrics when available: actual iterations, unique chunks retrieved, duplicate chunk count, and total retrieved chunks.

Decomposition RAG runs also report optional metadata metrics when available: number of sub-questions, unique chunks retrieved, duplicate chunk count, and total retrieved chunks.

Corrective RAG runs also report optional metadata metrics when available: initial and final evidence sufficiency rates, correction rate, abstention rate, average correction rounds, and initial/final sufficiency scores.

Verifier-guided RAG runs also report optional metadata metrics when available: initial and final verification pass rates, revision rate, abstention rate, average initial/final verification scores, and supported/unsupported claim counts.

Self-RAG Style runs also report optional metadata metrics when available: retrieval rate, no-retrieval rate, initial and final critique pass rates, revision rate, abstention rate, warning rate, average initial/final support scores, average revision rounds, and supported/unsupported claim counts.

Confidence-aware RAG runs also report optional metadata metrics when available: average and median confidence score, abstention rate, warning rate, answer rate, coverage rate, average retrieval-score confidence, average evidence-overlap confidence, average answer-support confidence, accuracy on answered-only queries, selective accuracy, and selective risk.

Text GraphRAG runs also report optional metadata metrics when available: average seed chunks, average graph-expanded chunks, average final context chunks, average graph expansion depth, graph node count, and graph edge count.

RAPTOR-style RAG runs also report optional metadata metrics when available: average selected summary nodes, average selected leaf chunks, average final evidence count, hierarchy node count, hierarchy edge count, and hierarchy levels.

Agentic Text-only RAG runs also report optional metadata metrics when available: average agent steps, average tool calls, retrieval/verification/compression/confidence tool call rates, average unique evidence count, and agent failure rate.

It computes:

- `citation_coverage`: proportion of answers with at least one citation
- `citation_overlap_score`: lexical overlap between the answer and cited or retrieved chunks
- `unsupported_answer_flag`: true when lexical overlap is below a threshold

Treat these as quick screening signals, not proof that an answer is entailed by the evidence.

## 12. Results and Exports

Every run creates:

```text
runs/run_YYYYMMDD_HHMMSS/
  config.yaml
  metrics.json
  run_manifest.json
  predictions.jsonl
  retrieved_contexts.jsonl
  rag_card.md
```

For `Compression RAG`, `retrieved_contexts.jsonl` stores the original retrieved chunks and the compressed context used for generation.

For `Iterative RAG`, `retrieved_contexts.jsonl` stores the original question, each iteration query, retrieved chunks per iteration, intermediate answers, final selected evidence, and final answer.

For `Decomposition RAG`, `retrieved_contexts.jsonl` stores the original question, generated sub-questions, retrieved chunks per sub-question, final selected evidence, and final answer.

For `Corrective RAG`, `retrieved_contexts.jsonl` stores the original question, initial retrieved chunks, initial sufficiency score, corrected queries, corrected retrieved chunks, final selected evidence, final sufficiency score, final answer, and abstention status.

For `Verifier-guided RAG`, `retrieved_contexts.jsonl` stores the original question, retrieved chunks, initial generated answer, verification score and decision, verifier reason, revised answer when present, final verification score, final answer, and abstention status.

For `Self-RAG Style`, `retrieved_contexts.jsonl` stores the original question, retrieval decision, retrieved chunks if any, initial answer, critique mode, critique score and decision, critique reason, revised answers if any, final critique score and decision, final answer, abstention status, and warning status.

For `Confidence-aware RAG`, `retrieved_contexts.jsonl` stores the original question, retrieved chunks, retrieval scores, draft answer, confidence mode, confidence component scores, final confidence score, confidence decision, confidence explanation, final answer, abstention status, and warning status.

For `Text GraphRAG`, `retrieved_contexts.jsonl` stores the original question, seed retrieved chunks, graph-expanded chunks, final selected chunks, graph paths, graph index path, and final answer.

For `RAPTOR-style Hierarchical RAG`, `retrieved_contexts.jsonl` stores the original question, selected summary nodes, selected leaf chunks, expanded child chunks, final selected evidence, hierarchy path, and final answer.

For `Agentic Text-only RAG`, `retrieved_contexts.jsonl` stores the original question, agent plan, tool calls, retrieved chunks per step, verification result when used, confidence result when used, final selected evidence, and final answer.

For `Prompt-injection-resistant RAG`, `retrieved_contexts.jsonl` stores the original question, original retrieved chunks, injection scores and matched patterns, sanitized or filtered chunks, final context, final answer, and security-warning status.

For `Poisoning-aware Source-trust RAG`, `retrieved_contexts.jsonl` stores the original question, original retrieved chunks, per-chunk trust scores and reasons, filtered or downranked chunks, final context, final answer, and trust-warning status.

For `Access-controlled Privacy-aware RAG`, `retrieved_contexts.jsonl` stores original retrieved identifiers, per-chunk access decisions, blocked identifiers without blocked text, redacted/allowed context, the final answer, warning status, and abstention status.

Plugin runs may also include:

```text
error_log.jsonl
```

The `Results Preview` section shows the latest run.

Use `Results` for one run at a time. It shows top summary cards, run metadata, reproducibility manifest status, aggregate metrics, benchmark routing results, per-query metrics, predictions, retrieved contexts, RAG card preview, the full run manifest, and single-run report downloads.

Use `Leaderboard` for paper-ready ranking and reporting across runs. The paper-ready leaderboard includes run date, completion status, whether the run covered the full prepared query set, requested question count, evaluated question count, available question count, coverage percentage, configuration columns, benchmark coverage, and aggregate metrics. A run is marked `complete` only when requested and evaluated question counts match. Completed runs are selected by default for paper views; change the status filter to inspect incomplete runs. Use `Delete incomplete experiments` to remove incomplete run folders.

The `Leaderboard` page also shows a paper-readiness checklist, reproducibility metadata, run manifest status, metric validity notes, leaderboard plots, and downloads for CSV, Excel, LaTeX, Markdown, and paper-ready export zips.

Use `Comparison` for multi-run comparison. Select two or more runs, choose a comparison metric, then click `Compare selected runs`. The page shows every benchmark metric emitted by the selected runs, a best-run-by-metric table, a selected-metric ranking, reproducibility and comparability warnings, and all pairwise comparisons for the selected metric. CSV, LaTeX, and Markdown downloads are available for paper-ready comparison tables. `Paired Detail` lets you choose any two selected runs for a detailed paired statistical test.

Uploaded simulation batches are saved with `simulation_batch_id`, `simulation_batch_name`, and `simulation_name` in each run's `config.yaml`. Each click of `Run uploaded simulations` creates a fresh batch ID, even when the same YAML file is reused. On `Comparison`, use `Batch comparison` and click `Select batch` to select all runs from that uploaded batch at once. Older runs without explicit batch metadata are not grouped automatically.

`metrics.json` contains:

- run metadata
- selected benchmark ids
- aggregate metrics
- benchmark routing results
- latency
- per-query metrics

`run_manifest.json` contains the publication-grade reproducibility record for the run. Export zips include the manifest when present, and legacy runs without one remain available with `legacy_missing_manifest` status.

`rag_card.md` summarizes the run configuration, metrics, and known limitations.

## 13. Final Paper Workflow

Before using results in the paper:

1. Run the final experiment set with the same dataset profile, generator provider/model, embedding model, reranker setting, chunk size, overlap, top-k, benchmark set, and requested sample size.
2. Open `Leaderboard` and keep `Run status` filtered to `complete` unless incomplete runs are explicitly discussed.
3. Check the paper-readiness table. Treat `review` rows as limitations to mention in the paper.
4. Download the leaderboard table and reproducibility metadata for the methods appendix.
5. Open `Comparison`, select the runs that belong to the same controlled comparison, choose the primary metric, and click `Compare selected runs`.
6. Use the best-run-by-metric table and selected-metric ranking for the Results section.
7. Use `Paired Detail` only for two-run statistical claims on paired per-query metrics.
8. Generate the comparison paper export zip and use `paper_results_summary.md`, `metric_validity_notes.md`, `paper_readiness_checklist.md`, and the plot captions as paper drafting material.
9. Avoid claiming one technique is best unless dataset, benchmark, query count, generator/model, and retrieval settings are controlled.

## 14. Settings

Use `Settings` to save UI defaults in:

```text
configs/user_settings.yaml
```

You can set defaults for:

- dataset
- benchmark
- technique
- generator provider
- generator model
- embedding model
- reranker
- chunk size
- overlap
- top-k
- sample size
- temperature
- max tokens

API keys are not saved in Settings. Settings can save the default provider, a default model ID per provider, and a sanitized Custom base URL.

## 15. Custom Technique Plugins

Use `Custom Technique Upload` to load local custom RAG techniques.

Plugin folder:

```text
plugins/<plugin_name>/
```

Required files:

```text
manifest.yaml
technique.py
```

`manifest.yaml` example:

```yaml
name: My Custom RAG
version: "0.1.0"
author: Your Name
description: Short description.
compatible_task_types:
  - question_answering
```

`technique.py` must define:

```python
class CustomRAGTechnique:
    def run_query(self, question, config):
        return {
            "answer": "answer text",
            "retrieved_docs": [],
            "citations": [],
            "metadata": {},
        }
```

Only test plugins you trust. Running a plugin executes local Python code.

## 16. Common Workflows

### ToyRAG BM25 Smoke Test

1. Open `Run Experiment`.
2. Select `ToyRAG-Demo`.
3. Select `BM25-RAG`.
4. Select `QA Benchmark`.
5. Keep generator as `mock`.
6. Click `Prepare Missing Assets`.
7. Click `Run Experiment`.

### OpenBookQA MCQ Benchmark

1. Open `Run Experiment`.
2. Select `OpenBookQA`.
3. Select `MCQ Benchmark`.
4. Select `BM25-RAG` or another implemented retrieval technique.
5. Click `Prepare Missing Assets`.
6. Run the experiment.
7. Review `mcq_accuracy` and `invalid_response_rate`.

With the mock generator, MCQ accuracy may be low because mock answers are placeholders.

### Faithfulness Proxy Check

1. Select a retrieval technique such as `BM25-RAG`, `Hybrid-RAG`, or `Rerank-RAG`.
2. Select `Faithfulness`.
3. Run the experiment.
4. Review citation coverage, lexical overlap, and unsupported answer flag.

Remember that this is lexical overlap, not NLI entailment.

## 17. Troubleshooting

### Streamlit Does Not Start

Use the project venv explicitly:

```bat
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS Sleeps During Long Experiments

If macOS sleeps, long Streamlit/Ollama experiments can pause, disconnect, or terminate. Start TextRAG-Lab with sleep prevention before running long experiments:

```bash
bash scripts/run_macos_awake.sh
```

Equivalent direct command:

```bash
caffeinate -dimsu .venv/bin/python -m streamlit run app.py
```

Keep that terminal open until the experiment finishes. You can also set macOS battery/display settings to prevent sleep while plugged in.

### NumPy, PyArrow, xxhash, or Other Compiled Extension Error

If an error mentions incompatible compiled modules such as `cp313` while the venv uses Python 3.10, recreate the venv:

```bat
rmdir /s /q .venv
install_windows.bat
```

If you only need a quick repair, reinstall the failing wheel inside `.venv`, but a clean venv is safer.

### Missing rank-bm25

Run:

```bat
install_windows.bat
```

### Missing sentence-transformers or FAISS

Dense, Hybrid, Rerank, HyDE, Compression, Iterative, Decomposition, Corrective, and Verifier-guided workflows may need:

- `sentence-transformers`
- `faiss-cpu`
- a compatible local PyTorch stack

Use BM25-RAG for simpler local smoke tests.

### Dataset Download Fails

Check:

- internet connection
- HuggingFace availability
- `datasets` package import
- available disk space

### Readiness Reports Missing Assets

Click `Prepare Missing Assets` on `Run Experiment`, or use `Dataset Manager` for more control.

### Generator Fails

Check:

- the selected provider's API key or environment variable, for hosted providers and protected local/custom endpoints
- model id
- provider selection
- Ollama server status, for local Ollama runs
- network access
- `.env` formatting

Use `mock` for local runs that do not need network access.

## 18. Current Limitations

- Many registry entries are catalog-only and marked coming soon.
- `demo`, `mini`, and `small` profiles are for development and smoke testing.
- Mock generation is deterministic placeholder behavior.
- Faithfulness uses lexical overlap, not entailment.
- Confidence-aware RAG uses heuristic confidence proxies, not calibrated probabilities.
- Text GraphRAG uses a local lexical/entity-style chunk graph, not Microsoft GraphRAG, Neo4j, community detection, or LLM-generated knowledge graphs.
- RAPTOR-style RAG is a lightweight hierarchy baseline, not a full RAPTOR reproduction with learned clustering and recursive LLM summarization.
- Agentic Text-only RAG is deliberately constrained to safe internal tools and does not support web browsing, arbitrary code execution, shell access, or open-ended autonomous actions.
- Local dense retrieval depends on compatible compiled packages.
- Hosted generators require network access and a valid provider credential; Ollama and Custom require a running local or reachable server.
