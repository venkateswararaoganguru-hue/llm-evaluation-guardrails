"""Answer-level checks: citations, grounding, fact coverage, numbers.

These are deterministic heuristics. They are cheap, reproducible, and good
at catching obvious failures (invented numbers, citations that were never
retrieved, missing required facts). They do not understand paraphrase or
entailment the way an LLM-as-judge does, so in production they complement
— not replace — model-based evaluation. See README.
"""
from __future__ import annotations

import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "for", "and", "or", "at", "by", "with", "as", "it", "its",
    "this", "that", "you", "your", "we", "our", "they", "their", "each",
    "per", "up", "must", "can", "will", "should", "from", "into", "than",
    "then", "so", "if", "but", "not", "no", "yes", "do", "does", "have",
    "has", "had", "all", "any", "more", "most", "other", "some", "such",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def content_tokens(text: str) -> set[str]:
    """Lowercased alphanumeric tokens with stopwords removed."""
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS}


def citation_validity(citations: list[str], retrieved: list[str]) -> float:
    """Fraction of cited sources that were actually retrieved.

    An answer with no citations scores 0.0: in a RAG system that is
    expected to cite, an uncited answer is unverifiable.
    """
    if not citations:
        return 0.0
    retrieved_set = set(retrieved)
    valid = sum(1 for c in citations if c in retrieved_set)
    return valid / len(citations)


def invalid_citations(citations: list[str], retrieved: list[str]) -> list[str]:
    retrieved_set = set(retrieved)
    return [c for c in citations if c not in retrieved_set]


def grounding_score(answer: str, cited_contexts: list[str]) -> float:
    """Share of the answer's content tokens that appear in cited context.

    Only contexts from validly cited sources should be passed in; a
    citation to a source that was never retrieved contributes nothing.
    """
    answer_tokens = content_tokens(answer)
    if not answer_tokens:
        return 0.0
    context_tokens: set[str] = set()
    for ctx in cited_contexts:
        context_tokens |= content_tokens(ctx)
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def fact_coverage(answer: str, required_facts: list[str]) -> float:
    """Fraction of required fact phrases present (case-insensitive)."""
    if not required_facts:
        return 1.0
    lowered = answer.lower()
    found = sum(1 for fact in required_facts if fact.lower() in lowered)
    return found / len(required_facts)


def missing_facts(answer: str, required_facts: list[str]) -> list[str]:
    lowered = answer.lower()
    return [f for f in required_facts if f.lower() not in lowered]


def _normalise_number(raw: str) -> str:
    value = raw.replace(",", "")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return value.lstrip("0") or "0"


def extract_numbers(text: str) -> list[str]:
    return [_normalise_number(m) for m in _NUMBER_RE.findall(text)]


def unsupported_numbers(answer: str, cited_contexts: list[str]) -> list[str]:
    """Numbers stated in the answer that appear in no cited context.

    Invented figures (caps, dates, percentages, counts) are a common and
    high-impact hallucination mode, and this check catches them exactly.
    """
    supported: set[str] = set()
    for ctx in cited_contexts:
        supported |= set(extract_numbers(ctx))
    seen: list[str] = []
    for number in extract_numbers(answer):
        if number not in supported and number not in seen:
            seen.append(number)
    return seen
