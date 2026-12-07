# IET Software Experiment Preparation

Use this note when preparing TextRAG-Lab runs for the IET Software release paper.

## Dataset Validity Audit

Run the protocol-aware audit before publication tables:

```bash
python scripts/audit_dataset_validity.py \
  --project-root . \
  --datasets squad hotpotqa \
  --modes full \
  --output-dir runs/iet_software_dataset_audit
```

The audit must report zero hard errors for publication-valid profiles. Official-corpus answer overlap inside qrel-positive evidence is expected evidence overlap, not answer leakage. Repeated official question text and repeated official document content are warnings/statistics unless they expose duplicate IDs, duplicate qrel pairs, invalid qrels, split mixing, or exact duplicate complete evaluation/corpus records.

## Content Equivalence

TextRAG-Lab uses `sha256_normalized_document_text_v1` for publication-grade duplicate-content handling:

- Unicode NFKC normalization
- case folding
- leading/trailing trim
- internal whitespace collapse to one ASCII space
- no punctuation deletion
- no semantic or paraphrase matching
- SHA256 of the normalized text

Do not edit official downloaded `corpus.jsonl`, `queries.jsonl`, or `qrels.tsv` to remove repeated content. Preserve original document IDs, titles, text, and source metadata.

Rebuild chunks and dependent indexes when you need regenerated chunk artifacts to carry `content_id`:

```bash
python scripts/prepare_datasets.py --datasets squad hotpotqa --mode full --skip-download --chunk --skip-bm25 --skip-faiss --force
python scripts/prepare_datasets.py --datasets squad hotpotqa --mode full --skip-download --bm25 --force
```

Build FAISS only when dense/hybrid/reranked experiments require it.

## Retrieval Metrics

Publication retrieval metrics are content-equivalence-aware. For each query, retrieved document IDs and qrel-positive document IDs are mapped to content IDs. Repeated retrieved content is collapsed at its highest-ranked occurrence before Recall, Precision, Hit Rate, MRR, MAP, and nDCG are computed.

Run artifacts keep both views:

- `recall_at_k`, `precision_at_k`, `hit_at_k`, `mrr`, `map`, and `ndcg`: content-equivalence-aware metrics
- `raw_*`: original document-ID metrics
- `raw_retrieval_count`
- `content_deduplicated_retrieval_count`
- `duplicate_retrieved_content_count`

Use one metric policy consistently across paper leaderboard and comparison tables.

## Optional Query Deduplication

Ordinary runs keep all official query IDs. For publication sensitivity checks, simulation YAML may set:

```yaml
deduplicate_evaluation_queries: true
```

This removes only exact-equivalent selected queries with the same normalized question, same normalized reference answer, and identical relevant content-ID set. The run manifest records every excluded query ID and retained representative.
