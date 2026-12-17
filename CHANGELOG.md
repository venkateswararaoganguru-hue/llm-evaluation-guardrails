# Changelog

All notable changes to this project are documented here. Dates are the
actual dates changes were made.

## 2026-12-17

Initial public portfolio release of LLM Evaluation & Guardrails.

### Added
- Golden-dataset scoring (Recall@k / Precision@k / MRR), citation and grounding checks, unsupported-number flags, PII redaction, prompt-injection detection, RBAC document filtering, and a regression gate with CI-friendly exit codes, on synthetic data.
- Architecture guide in `docs/architecture.md` (component map, data
  flow, design decisions, limitations).
- `Makefile` with install/test/run targets matching the README
  commands, and an MIT `LICENSE`.
- 28 tests passing, including new edge-case coverage for empty/duplicate retrieval inputs.
