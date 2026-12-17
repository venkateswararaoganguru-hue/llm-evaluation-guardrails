"""Retrieval metrics: Recall@k, Precision@k, and MRR.

All functions take ranked retrieved source IDs and the set/list of
expected (relevant) source IDs from a golden dataset.
"""
from __future__ import annotations


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be a positive integer")


def recall_at_k(retrieved: list[str], expected: list[str], k: int = 3) -> float:
    """Fraction of expected sources present in the top-k retrieved."""
    _validate_k(k)
    if not expected:
        return 0.0
    hits = len(set(retrieved[:k]) & set(expected))
    return hits / len(set(expected))


def precision_at_k(retrieved: list[str], expected: list[str], k: int = 3) -> float:
    """Fraction of the top-k retrieved sources that are expected.

    The denominator is k (not len(retrieved)), so returning fewer than k
    results is penalised rather than rewarded.
    """
    _validate_k(k)
    if not retrieved:
        return 0.0
    hits = len(set(retrieved[:k]) & set(expected))
    return hits / k


def mean_reciprocal_rank(retrieved: list[str], expected: list[str]) -> float:
    """Reciprocal rank of the first expected source (0 if none retrieved)."""
    expected_set = set(expected)
    for rank, source_id in enumerate(retrieved, start=1):
        if source_id in expected_set:
            return 1.0 / rank
    return 0.0
