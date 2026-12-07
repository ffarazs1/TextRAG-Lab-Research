# Changelog

All notable changes to TextRAG-Lab are recorded here.

## Unreleased

- Add strict manifest replay, additive source/registry/output identities, and explicit reproducibility reports.
- Preserve legacy embedded per-query metric records without rewriting historical runs.
- Strengthen query/source/graph checkpoint guards, batch run identity recovery, and paired-comparison settings checks.
- Package registry resources in wheels and exercise installed BM25/Mock execution.
- Preserve technique and dataset labels when plotting persisted run records; verify actual figure generation.
- Add bounded capability validation, persisted replay/resume evidence, measured test/coverage reports, and gated frozen-study preparation.
- Document the three-level contract, research-tool positioning, release gates, limitations and factual reviewer recommendations in `docs/iet-review/`.

## 0.1.0 - 2026-12-01

### Added

- Profile-isolated dataset preparation for demo, mini, small, and full runs.
- Dataset validity metadata and audit reporting for split mixing, leakage, qrels, duplicates, and publication validity.
- Publication-grade run manifests with seeds, fingerprints, runtime metadata, dependencies, and configuration snapshots.
- Statistical comparison safeguards, metric-direction-aware rankings, seeded bootstrap confidence intervals, paired effect sizes, and Holm correction.
- Pytest/coverage configuration and GitHub Actions CI for Python 3.12.
- Release metadata: MIT license, citation file, package metadata, changelog, release checklist, reproducibility notes, and clean source archive builder.

### Limitations

- Many dataset adapters create derived or synthetic local retrieval corpora and are not standard benchmark reproductions.
- Demo, mini, and small profiles are for development and smoke testing.
- Mock generation is deterministic placeholder behavior, not a language-model evaluation.
- No DOI is assigned in this repository; archive a tagged release with Zenodo to mint one.
