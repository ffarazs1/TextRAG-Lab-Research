# Batch Dataset Preparation

Use `scripts/prepare_datasets.py` to prepare TextRAG-Lab datasets without launching Streamlit.

Run commands from the project root.

## Prepare All Datasets With The Mini Profile

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets all --mode mini
```

Implemented datasets are prepared. Catalog-only coming-soon datasets are skipped with a clean message.

## Prepare One Dataset

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets squad --mode mini
```

Use `--sample-size` to override the registry default:

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets squad --mode mini --sample-size 50
```

## Prepare Full Datasets

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets squad --mode full
```

Full mode passes `sample_size=None` to the implemented downloader. Full-mode and FAISS warnings are printed, but the command runs unattended by default.

To prepare all implemented datasets in full mode and leave the command running:

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets all --mode full
```

To run full preparation in batches of five datasets:

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets all --mode full --batch-size 5 --batch-index 1
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets all --mode full --batch-size 5 --batch-index 2
```

Use `--confirm-full` only when you want the old interactive confirmation prompts.

## Rebuild Chunks

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets squad --skip-download --chunk --skip-bm25 --skip-faiss --force
```

## Rebuild BM25

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets squad --skip-download --bm25 --force
```

## Rebuild FAISS

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets squad --skip-download --faiss --embedding-model sentence-transformers/all-MiniLM-L6-v2 --force
```

## Dry Run

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets all --mode mini --dry-run
```

Dry run prints planned work and does not write dataset files, indexes, reports, or logs.

## Resume Failed Preparation

```bat
.\.venv\Scripts\python.exe scripts\prepare_datasets.py --datasets squad --mode mini --resume
```

The pipeline reuses existing processed files, chunks, and indexes. Use `--force` only when you want to rebuild existing outputs.

## Output Reports

Each dataset writes:

```text
datasets/<dataset_id>/build_report.json
```

Each command writes a global log:

```text
runs/dataset_preparation_logs/prepare_YYYYMMDD_HHMMSS.json
```
