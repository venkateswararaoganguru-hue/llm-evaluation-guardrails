# Architecture

Deterministic evaluation and guardrails for RAG/LLM applications,
built as a portfolio implementation on **synthetic data only**. The
checks complement — not replace — LLM-as-judge evaluation and tracing
platforms such as LangSmith.

## Data flow

```text
data/golden.jsonl ──────┐
data/sample_outputs ────┼──► evalguard.runner ──► JSON + Markdown report
data/documents.jsonl ───┘         │                + regression gate (exit 0/1)
                                  │
            ┌─────────────────────┼──────────────────────┐
            ▼                     ▼                      ▼
     evalguard.metrics    evalguard.grounding    evalguard.guardrails
     Recall@k, Prec@k,    citation validity,     PII redaction, injection
     MRR                  grounding, fact        patterns, RBAC filter
                          coverage, unsupported
                          numbers
                                  │
                                  ▼
                          evalguard.api (FastAPI)
            /health /evaluate /redact /check-prompt /filter-documents
```

## Components

| Module | Responsibility |
|---|---|
| `evalguard/runner.py` | Loads JSONL inputs, scores each golden case (`evaluate_case`), aggregates (`summarise`), applies `Thresholds` in `evaluate_gate`, renders the Markdown report. |
| `evalguard/metrics.py` | Retrieval metrics with validated `k`: `recall_at_k`, `precision_at_k`, `mean_reciprocal_rank`. |
| `evalguard/grounding.py` | Citation validity against the retrieved set, token-overlap grounding score, required-fact coverage, unsupported-number detection. |
| `evalguard/guardrails.py` | PII detection/redaction (findings never echo the value), prompt-injection patterns, `allowed_roles` document filtering and RBAC-violation detection. |
| `evalguard/cli.py` | `evalguard` entry point; non-zero exit when the gate fails, `--no-gate` for report-only runs. |
| `evalguard/api.py` | The same checks as HTTP endpoints for inline use. |
| `data/` | Synthetic policy documents, golden questions, and sample outputs — including deliberately flawed cases (invented figure, invalid citation, injection + PII + RBAC breach) so failures are demonstrable. |

## Design decisions

- **Deterministic first.** Every check is a pure function of its
  inputs, so a score change always means the system or the data
  changed — never judge-model variance. That is what makes the
  regression gate safe to block a deploy on.
- **The gate is the product.** Reports inform; thresholds with a
  non-zero exit code enforce. Thresholds are explicit configuration,
  not constants buried in scoring code.
- **Guardrails are shared, not duplicated.** The PII/injection/RBAC
  functions used to score recorded outputs are the same ones exposed
  via the API for inline checks, so offline and online behaviour
  cannot drift apart.
- **Flawed fixtures are first-class.** The sample outputs include
  known-bad answers with known flags; if an evaluator stops catching
  them, the test suite fails.

## Limitations

- Grounding is token overlap: paraphrase scores low, copied-but-wrong
  text scores high, and there is no entailment check.
- Citation validity proves the cited source was retrieved, not that
  it supports the claim.
- PII and injection detection are pattern-based; names, addresses,
  obfuscated PII, and novel injection phrasings can evade them.
- The role model is flat (plus `admin`); production needs
  group/attribute policies enforced before retrieval, not after.
