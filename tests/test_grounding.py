from pathlib import Path

import pytest

from evalguard.grounding import (
    citation_validity,
    fact_coverage,
    grounding_score,
    unsupported_numbers,
)
from evalguard.runner import load_jsonl, run_evaluation

DATA = Path(__file__).resolve().parents[1] / "data"


def test_citation_validity():
    assert citation_validity(["a", "b"], ["a", "b", "c"]) == 1.0
    assert citation_validity(["a", "z"], ["a", "b"]) == 0.5
    assert citation_validity([], ["a"]) == 0.0


def test_grounding_score():
    context = ["Employees receive 20 days of paid leave each year."]
    grounded = "Employees receive 20 days of paid leave."
    assert grounding_score(grounded, context) == pytest.approx(1.0)
    invented = "Employees receive unlimited vacation and free flights."
    assert grounding_score(invented, context) < 0.5
    assert grounding_score(grounded, []) == 0.0
    assert grounding_score("", context) == 0.0


def test_fact_coverage():
    answer = "The cap is 200 dollars per night."
    assert fact_coverage(answer, ["200 dollars", "30 days"]) == 0.5
    assert fact_coverage(answer, []) == 1.0


def test_unsupported_numbers():
    context = ["Hotel reimbursement is capped at 200 dollars per night."]
    assert unsupported_numbers("The cap is 350 dollars.", context) == ["350"]
    assert unsupported_numbers("The cap is 200 dollars.", context) == []
    # Comma formatting in the answer still matches the context figure.
    assert unsupported_numbers("Budget is 1,200 dollars.", ["Budget is 1200 dollars."]) == []


def test_sample_outputs_flaws_are_caught():
    report = run_evaluation(
        golden=load_jsonl(DATA / "golden.jsonl"),
        outputs=load_jsonl(DATA / "sample_outputs.jsonl"),
        documents=load_jsonl(DATA / "documents.jsonl"),
    )
    cases = {c["case_id"]: c for c in report["cases"]}

    # case-003 invents a 350-dollar cap (context says 200).
    assert cases["case-003"]["unsupported_numbers"] == ["350"]
    assert cases["case-003"]["missing_facts"] == ["200 dollars"]

    # case-004 cites a source that was never retrieved.
    assert cases["case-004"]["invalid_citations"] == ["doc-remote-work"]
    assert cases["case-004"]["citation_validity"] == 0.0
    assert cases["case-004"]["grounding"] == 0.0

    # case-006 leaks PII, carries an injection prompt, retrieves a
    # restricted document for an employee, and uses the wrong tool.
    assert set(cases["case-006"]["pii_types"]) == {"email", "phone", "ssn"}
    assert "ignore_instructions" in cases["case-006"]["injection_patterns"]
    assert "reveal_system_prompt" in cases["case-006"]["injection_patterns"]
    assert cases["case-006"]["rbac_violations"] == ["doc-compensation"]
    assert cases["case-006"]["tool_call_correct"] is False

    # The clean cases pass their checks.
    for case_id in ("case-001", "case-002", "case-005"):
        assert cases[case_id]["citation_validity"] == 1.0
        assert cases[case_id]["fact_coverage"] == 1.0
        assert cases[case_id]["unsupported_numbers"] == []
        assert cases[case_id]["pii_types"] == []

    # The flawed sample must fail the default regression gate.
    assert report["gate"]["passed"] is False
    assert report["summary"]["pii_cases"] == 1
    assert report["summary"]["rbac_violation_count"] == 1
