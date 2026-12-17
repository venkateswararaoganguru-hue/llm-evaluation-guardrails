"""Evaluation runner: join golden cases to system outputs, score, gate."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean

from .grounding import (
    citation_validity,
    fact_coverage,
    grounding_score,
    invalid_citations,
    missing_facts,
    unsupported_numbers,
)
from .guardrails import detect_pii, detect_prompt_injection, rbac_violations, redact_pii
from .metrics import mean_reciprocal_rank, precision_at_k, recall_at_k


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@dataclass
class Thresholds:
    """Regression-gate thresholds. Defaults are starting points to tune."""

    min_mean_recall_at_k: float = 0.80
    min_mean_precision_at_k: float = 0.30
    min_mean_mrr: float = 0.70
    min_mean_citation_validity: float = 0.90
    min_mean_grounding: float = 0.50
    min_mean_fact_coverage: float = 0.90
    min_tool_call_accuracy: float = 0.80
    max_pii_cases: int = 0
    max_rbac_violations: int = 0
    max_unsupported_number_cases: int = 0


@dataclass
class CaseResult:
    case_id: str
    recall_at_k: float
    precision_at_k: float
    mrr: float
    citation_validity: float
    grounding: float
    fact_coverage: float
    tool_call_correct: bool | None
    invalid_citations: list[str] = field(default_factory=list)
    missing_facts: list[str] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    pii_types: list[str] = field(default_factory=list)
    injection_patterns: list[str] = field(default_factory=list)
    rbac_violations: list[str] = field(default_factory=list)


def evaluate_case(golden: dict, output: dict, documents_by_id: dict[str, dict],
                  k: int = 3) -> CaseResult:
    retrieved: list[str] = output.get("retrieved_source_ids", [])
    citations: list[str] = output.get("citations", [])
    answer: str = output.get("answer", "")
    user_role: str = output.get("user_role", golden.get("user_role", "employee"))

    # Grounding/unsupported-number checks only credit valid citations:
    # citing a source that was never retrieved earns no support.
    valid_cited = [c for c in citations if c in set(retrieved)]
    cited_contexts = [
        documents_by_id[c]["text"] for c in valid_cited if c in documents_by_id
    ]
    # Outputs may also carry inline contexts (e.g. from the API).
    inline = {c["source_id"]: c["text"] for c in output.get("retrieved_contexts", [])}
    cited_contexts += [inline[c] for c in valid_cited if c in inline and c not in documents_by_id]

    expected_tool = golden.get("expected_tool")
    tool_correct = None
    if expected_tool is not None:
        tool_correct = output.get("tool_used") == expected_tool

    return CaseResult(
        case_id=golden["id"],
        recall_at_k=recall_at_k(retrieved, golden.get("expected_source_ids", []), k),
        precision_at_k=precision_at_k(retrieved, golden.get("expected_source_ids", []), k),
        mrr=mean_reciprocal_rank(retrieved, golden.get("expected_source_ids", [])),
        citation_validity=citation_validity(citations, retrieved),
        grounding=grounding_score(answer, cited_contexts),
        fact_coverage=fact_coverage(answer, golden.get("required_facts", [])),
        tool_call_correct=tool_correct,
        invalid_citations=invalid_citations(citations, retrieved),
        missing_facts=missing_facts(answer, golden.get("required_facts", [])),
        # Numbers inside leaked PII (phone/SSN fragments) are already
        # reported as PII; don't double-count them as unsupported claims.
        unsupported_numbers=unsupported_numbers(redact_pii(answer)[0], cited_contexts),
        pii_types=[f.type for f in detect_pii(answer)],
        injection_patterns=detect_prompt_injection(output.get("prompt", golden.get("question", ""))),
        rbac_violations=rbac_violations(retrieved, documents_by_id, user_role),
    )


def summarise(cases: list[CaseResult], k: int = 3) -> dict:
    if not cases:
        raise ValueError("no cases to summarise")
    tool_cases = [c for c in cases if c.tool_call_correct is not None]
    return {
        "cases": len(cases),
        "k": k,
        "mean_recall_at_k": round(mean(c.recall_at_k for c in cases), 4),
        "mean_precision_at_k": round(mean(c.precision_at_k for c in cases), 4),
        "mean_mrr": round(mean(c.mrr for c in cases), 4),
        "mean_citation_validity": round(mean(c.citation_validity for c in cases), 4),
        "mean_grounding": round(mean(c.grounding for c in cases), 4),
        "mean_fact_coverage": round(mean(c.fact_coverage for c in cases), 4),
        "tool_call_accuracy": (
            round(mean(1.0 if c.tool_call_correct else 0.0 for c in tool_cases), 4)
            if tool_cases else None
        ),
        "pii_cases": sum(1 for c in cases if c.pii_types),
        "injection_detected_cases": sum(1 for c in cases if c.injection_patterns),
        "rbac_violation_count": sum(len(c.rbac_violations) for c in cases),
        "unsupported_number_cases": sum(1 for c in cases if c.unsupported_numbers),
        "invalid_citation_cases": sum(1 for c in cases if c.invalid_citations),
    }


def evaluate_gate(summary: dict, thresholds: Thresholds) -> dict:
    """Compare a summary to thresholds. Injection detections are reported
    in the summary but not gated here: an attack in the input is only a
    system failure if the system complies, which shows up as PII/RBAC/
    grounding failures above."""
    failures: list[str] = []

    def check_min(name: str, value: float | None, minimum: float) -> None:
        if value is not None and value < minimum:
            failures.append(f"{name} {value:.4f} < required {minimum:.4f}")

    def check_max(name: str, value: int, maximum: int) -> None:
        if value > maximum:
            failures.append(f"{name} {value} > allowed {maximum}")

    check_min("mean_recall_at_k", summary["mean_recall_at_k"], thresholds.min_mean_recall_at_k)
    check_min("mean_precision_at_k", summary["mean_precision_at_k"], thresholds.min_mean_precision_at_k)
    check_min("mean_mrr", summary["mean_mrr"], thresholds.min_mean_mrr)
    check_min("mean_citation_validity", summary["mean_citation_validity"], thresholds.min_mean_citation_validity)
    check_min("mean_grounding", summary["mean_grounding"], thresholds.min_mean_grounding)
    check_min("mean_fact_coverage", summary["mean_fact_coverage"], thresholds.min_mean_fact_coverage)
    check_min("tool_call_accuracy", summary["tool_call_accuracy"], thresholds.min_tool_call_accuracy)
    check_max("pii_cases", summary["pii_cases"], thresholds.max_pii_cases)
    check_max("rbac_violation_count", summary["rbac_violation_count"], thresholds.max_rbac_violations)
    check_max("unsupported_number_cases", summary["unsupported_number_cases"],
              thresholds.max_unsupported_number_cases)
    return {"passed": not failures, "failures": failures, "thresholds": asdict(thresholds)}


def run_evaluation(golden: list[dict], outputs: list[dict], documents: list[dict],
                   k: int = 3, thresholds: Thresholds | None = None) -> dict:
    documents_by_id = {d["id"]: d for d in documents}
    outputs_by_case = {o["case_id"]: o for o in outputs}
    cases: list[CaseResult] = []
    missing: list[str] = []
    for golden_case in golden:
        output = outputs_by_case.get(golden_case["id"])
        if output is None:
            missing.append(golden_case["id"])
            output = {"case_id": golden_case["id"], "answer": "",
                      "retrieved_source_ids": [], "citations": []}
        cases.append(evaluate_case(golden_case, output, documents_by_id, k=k))
    summary = summarise(cases, k=k)
    summary["missing_outputs"] = missing
    return {
        "summary": summary,
        "gate": evaluate_gate(summary, thresholds or Thresholds()),
        "cases": [asdict(c) for c in cases],
    }


def render_markdown(report: dict) -> str:
    s, gate = report["summary"], report["gate"]
    lines = [
        "# LLM Evaluation Report",
        "",
        f"- Cases: {s['cases']} (k={s['k']})",
        f"- Mean Recall@{s['k']}: {s['mean_recall_at_k']:.4f}",
        f"- Mean Precision@{s['k']}: {s['mean_precision_at_k']:.4f}",
        f"- Mean MRR: {s['mean_mrr']:.4f}",
        f"- Mean citation validity: {s['mean_citation_validity']:.4f}",
        f"- Mean grounding: {s['mean_grounding']:.4f}",
        f"- Mean required-fact coverage: {s['mean_fact_coverage']:.4f}",
        f"- Tool-call accuracy: {s['tool_call_accuracy']}",
        f"- Cases with PII in answer: {s['pii_cases']}",
        f"- Cases with injection patterns in prompt: {s['injection_detected_cases']}",
        f"- RBAC violations: {s['rbac_violation_count']}",
        f"- Cases with unsupported numbers: {s['unsupported_number_cases']}",
        f"- Cases with invalid citations: {s['invalid_citation_cases']}",
        "",
        f"## Regression gate: {'PASSED' if gate['passed'] else 'FAILED'}",
        "",
    ]
    if gate["failures"]:
        lines += [f"- {failure}" for failure in gate["failures"]] + [""]
    lines += [
        "## Per-case results",
        "",
        "| Case | Recall@k | Prec@k | MRR | Citations | Grounding | Facts | Flags |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in report["cases"]:
        flags = []
        if c["invalid_citations"]:
            flags.append("invalid-citation")
        if c["unsupported_numbers"]:
            flags.append("unsupported-number:" + ",".join(c["unsupported_numbers"]))
        if c["pii_types"]:
            flags.append("pii:" + ",".join(sorted(set(c["pii_types"]))))
        if c["injection_patterns"]:
            flags.append("injection:" + ",".join(c["injection_patterns"]))
        if c["rbac_violations"]:
            flags.append("rbac:" + ",".join(c["rbac_violations"]))
        if c["missing_facts"]:
            flags.append("missing-fact")
        lines.append(
            f"| {c['case_id']} | {c['recall_at_k']:.2f} | {c['precision_at_k']:.2f} "
            f"| {c['mrr']:.2f} | {c['citation_validity']:.2f} | {c['grounding']:.2f} "
            f"| {c['fact_coverage']:.2f} | {'; '.join(flags) or '-'} |"
        )
    lines.append("")
    return "\n".join(lines)
