# TextRAG-Lab

Reproducible Software Engineering for Controlled Evaluation of Retrieval-Augmented Generation Systems.

TextRAG-Lab supports controlled RAG experiments, manifest-driven replay, durable checkpoints, query-aligned comparisons, content-equivalence-aware retrieval evaluation and statistical verification. It exports tables and vector figures from saved records.

## Quick start (Python 3.12)

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock-py312.txt
python -m pip install --no-deps .
python -m pip check
python scripts/reproducibility_demo.py --output-dir reviewer-demo
```

This bounded BM25/Mock demonstration uses synthetic data without API keys, model downloads or real LLM generation. See REVIEWER_GUIDE.md for installation, replay, tests and inference-free statistical verification.

## Measured validation

The frozen research execution had 204 local tests pass with zero skips; hosted CI had 201 passes and three neural skips. Local/hosted overall branch-aware coverage was 45.31%/44.15%; configured core coverage was 65.74%. Twenty implemented technique paths passed bounded smokes; a 190-row capability matrix documents scope. These measurements do not comprehensively validate every external dataset adapter or catalogue component.

The completed SQuAD/HotpotQA study used five systems and 3,000 ordered questions per condition: 30,000 evaluations. All ten manifests passed; independent metric recomputation made 720,000 comparisons without mismatches. Statistical inputs, sanitized manifests and numerical per-query records are in the separate research-evidence archive. Rerank had the highest observed F1; Dense did not consistently improve over BM25.

Configuration/artifact identity is distinct from deterministic execution agreement. One bounded real-model replay showed observed agreement; temperature zero does not establish determinism or stochastic equivalence. Historical immutable model/endpoint provenance is unknown. Dataset audits retain 119 warnings. Latency is hardware dependent.

## Availability and citation

Publication candidate only. Proposed repository: `ffarazs1/TextRAG-Lab-Research`; public URL, public commit, release and DOI are PENDING author authorization and actual verification. No existing private history will be exposed. Version 0.1.0 refers to the frozen study software; publication metadata changes are documented in RELEASE_PROVENANCE.md. Software is MIT. Third-party assets and research evidence have separate terms: DATA_AND_MODEL_LICENSING.md.
