# Reproducibility contract and acceptance criteria

TextRAG-Lab defines reproducibility at three levels. Passing one level does not imply the next. The contract applies to saved inputs and compatible executable software; assets must remain available and provider behavior is external to the platform.

## Level A configuration and artifacts

Replay restores every saved comparison-critical `ExperimentConfig` field and the saved ordered query identifiers. Selection is a deterministic prefix of the prepared query file, optionally followed by exact-equivalence filtering; the experiment seed is not a second random query sampler. Dataset preparation has its own sampling seed and protocol. Missing IDs, duplicate IDs, profile mismatch, missing critical metadata, changed file bytes, and unsupported schemas reject replay before inference. Replay never downloads replacement data, rebuilds indexes, changes a model, or takes a new sample.

Schema 2 records SHA-256 for corpus, queries, query relevance judgments (qrels), chunks and recorded indexes, executable package source (including prompt builders and metric code), registry YAML, and four persisted output files. Paths may differ between machines; identities must match at the paths resolved for the selected profile. All recorded existing retrieval artifacts are checked, including optional ones. Newly present unrecorded artifacts cause rejection. File hashes identify bytes, not the upstream source's scientific correctness or authenticity. Retain a trusted external checksum for the manifest itself.

Acceptance: resolved configuration equality, exact ordered query-ID list and hash equality, and successful preflight and post-execution verification of recorded inputs. The JSON report preserves original/replay run IDs, original manifest path/hash, settings, environment differences, and checks. A source-only Git SHA is insufficient for a dirty checkout; schema 2 also records executable file hashes.

Historical schema 1 manifests remain readable but cannot retrospectively supply missing source/output checksums. An unrecorded or unresolved Ollama endpoint requires an explicit operator supplement, which is recorded as reconstructed provenance. Such supplementation must never be described as newly discovered historical evidence. Legacy checkpoints similarly lack the new source/query-order integrity fields.

## Level B deterministic execution

The measured fixture uses actual ToyRAG preparation, chunk creation, BM25 indexing/search, deterministic Mock technique output, evaluation, checkpoint/result/manifest persistence, replay, comparison, and paper export. It is a software regression scenario, not a RAG quality benchmark. Many technique Mock branches return fixed answers without calling the generator factory; this is the actual implemented behavior.

| Property | Acceptance rule |
|---|---|
| Exact artifact equality | SHA-256 equality of input bytes; raw output-file equality reported separately |
| Query-set equality | Identical unique membership in all three per-query output files |
| Query-order equality | Exact saved order in each file; no dropped/extra/duplicate query |
| Retrieval-ranking equality | Exact ordered chunk IDs per query |
| Retrieval evidence equality | Context structure/text equal; numeric values use absolute tolerance 1e-12, relative tolerance zero |
| Per-query output agreement | Exact question/reference/answer/raw answer/choice/parsed MCQ/citation fields; runtime metadata paths are excluded |
| Per-query metrics | Equal keys/structure and finite numeric values within absolute tolerance 1e-12 |
| Aggregate metrics | Equal keys/structure and finite numeric values within absolute tolerance 1e-12; replay-minus-original deltas also reported |
| Pause/resume | One committed query before pause, full final count after resume, each query exactly once in predictions, contexts, and per-query metrics; deterministic semantic comparison passes |

The tolerance permits negligible floating-point accumulation differences; it is not a tolerance for changed rankings or text. Callers may set `--absolute-tolerance 0` for strict numeric equality. Timing keys `latency_seconds`, `average_latency_seconds`, `total_latency_seconds`, and the separate `latency` block are excluded from metric equality. Timing and run IDs make raw JSON byte equality an unsuitable universal success condition. Hardware performance requires separate measurements.

BM25/Mock equivalence is demonstrated on the recorded host. Neural inference/retrieval can depend on library versions, weights, hardware, floating-point kernels, threading, and tie handling. No guarantee extends from this fixture to every technique/mode. Python, NumPy, and Torch seeding is recorded; PYTHONHASHSEED must be supplied at process launch if interpreter hash order matters.

## Level C stochastic generators

Temperature zero does not guarantee identical output. Preserve provider and effective endpoint, model label, actual model digest/revision when obtainable, generation settings, prompt version plus executable source, query IDs, retrieved contexts/rankings, answers, per-query metrics, environment, and provider response metadata where available. Current generator digest/revision fields are often empty; the manifest records model labels and cannot certify unchanged model weights. Archive Ollama model inspection responses and immutable Hugging Face snapshots separately before a research release.

Real replay reports `OBSERVED_AGREEMENT` or `OBSERVED_DIFFERENCES`, along with exact agreement counts, rankings, metric deltas, paired token-F1 statistics, and compatible-pair checks. Neither outcome establishes statistical equivalence from a single replay. A future stochastic consistency study should preregister independent repetitions, common query IDs, primary metrics, practical equivalence margins, and a multiplicity family; compute paired difference confidence intervals and assess whether they lie wholly inside the margins. Report answer agreement and retrieval stability separately. A non-significant Wilcoxon test is not an equivalence test. No stochastic consistency study was performed for this revision package.

## Report outcomes

- `VALIDATED`: preflight completed; execution was not requested.
- `NOT_PERFORMED`: missing/invalid provenance, unavailable/changed artifacts, missing credentials/readiness, malformed inputs, or incompatible executable source prevented safe replay.
- `EXECUTION_FAILED`: inference/execution was attempted but did not complete; this is not a completed reproducibility mismatch.
- `PASS` / `FAIL`: completed Mock execution met / did not meet deterministic checks.
- `OBSERVED_AGREEMENT` / `OBSERVED_DIFFERENCES`: completed real-provider observation, with the Level C limits above.

Run `python scripts/replay_experiment.py MANIFEST --project-root PROJECT --output-dir NEW_DIRECTORY` for validation; add `--execute` only when inference is intended. Existing output directories and the original run directory are rejected.
