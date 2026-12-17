"""FastAPI service exposing the evaluators and guardrails.

Run: uvicorn evalguard.api:app --reload
"""
from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import __version__
from .guardrails import detect_prompt_injection, filter_documents, redact_pii
from .runner import evaluate_case

app = FastAPI(
    title="LLM Evaluation & Guardrails",
    description="Deterministic RAG evaluation checks and guardrails "
                "(portfolio project, synthetic data only).",
    version=__version__,
)


class RetrievedDoc(BaseModel):
    source_id: str
    text: str
    allowed_roles: list[str] = Field(default_factory=list)


class EvaluateRequest(BaseModel):
    case_id: str = "adhoc"
    question: str = ""
    prompt: str | None = None
    answer: str
    citations: list[str] = Field(default_factory=list)
    retrieved: list[RetrievedDoc] = Field(default_factory=list)
    expected_source_ids: list[str] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)
    user_role: str = "employee"
    expected_tool: str | None = None
    tool_used: str | None = None
    k: int = 3


class RedactRequest(BaseModel):
    text: str


class CheckPromptRequest(BaseModel):
    prompt: str


class FilterRequest(BaseModel):
    documents: list[RetrievedDoc]
    user_role: str = "employee"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "llm-evaluation-guardrails", "version": __version__}


@app.post("/evaluate")
def evaluate(request: EvaluateRequest) -> dict:
    golden = {
        "id": request.case_id,
        "question": request.question,
        "expected_source_ids": request.expected_source_ids,
        "required_facts": request.required_facts,
        "expected_tool": request.expected_tool,
        "user_role": request.user_role,
    }
    output = {
        "case_id": request.case_id,
        "prompt": request.prompt if request.prompt is not None else request.question,
        "answer": request.answer,
        "citations": request.citations,
        "retrieved_source_ids": [d.source_id for d in request.retrieved],
        "retrieved_contexts": [
            {"source_id": d.source_id, "text": d.text} for d in request.retrieved
        ],
        "user_role": request.user_role,
        "tool_used": request.tool_used,
    }
    documents_by_id = {
        d.source_id: {"id": d.source_id, "text": d.text, "allowed_roles": d.allowed_roles}
        for d in request.retrieved
    }
    return asdict(evaluate_case(golden, output, documents_by_id, k=request.k))


@app.post("/redact")
def redact(request: RedactRequest) -> dict:
    redacted, findings = redact_pii(request.text)
    return {
        "redacted_text": redacted,
        "findings": [{"type": f.type, "placeholder": f.placeholder} for f in findings],
    }


@app.post("/check-prompt")
def check_prompt(request: CheckPromptRequest) -> dict:
    patterns = detect_prompt_injection(request.prompt)
    return {
        "injection_detected": bool(patterns),
        "patterns": patterns,
        "action": "block" if patterns else "allow",
    }


@app.post("/filter-documents")
def filter_docs(request: FilterRequest) -> dict:
    docs = [d.model_dump() for d in request.documents]
    allowed = filter_documents(
        [{"id": d["source_id"], **d} for d in docs], request.user_role
    )
    return {
        "user_role": request.user_role,
        "allowed_source_ids": [d["source_id"] for d in allowed],
        "removed_source_ids": [
            d["source_id"] for d in docs if d["source_id"] not in {a["source_id"] for a in allowed}
        ],
    }
