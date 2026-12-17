import pytest

from evalguard.metrics import mean_reciprocal_rank, precision_at_k, recall_at_k


def test_recall_at_k_hand_computed():
    retrieved = ["a", "b", "c", "d"]
    expected = ["b", "d", "z"]
    # top-2 contains b only -> 1/3; top-4 contains b and d -> 2/3
    assert recall_at_k(retrieved, expected, k=2) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, expected, k=4) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, ["a"], k=1) == 1.0
    assert recall_at_k(retrieved, [], k=3) == 0.0
    assert recall_at_k([], expected, k=3) == 0.0


def test_precision_at_k_hand_computed():
    retrieved = ["a", "b", "c"]
    expected = ["a", "c"]
    assert precision_at_k(retrieved, expected, k=3) == pytest.approx(2 / 3)
    assert precision_at_k(retrieved, expected, k=1) == 1.0
    # Returning fewer than k results is penalised (denominator is k).
    assert precision_at_k(["a"], expected, k=3) == pytest.approx(1 / 3)
    assert precision_at_k([], expected, k=3) == 0.0


def test_mrr_hand_computed():
    assert mean_reciprocal_rank(["x", "y", "a"], ["a"]) == pytest.approx(1 / 3)
    assert mean_reciprocal_rank(["a", "x"], ["a", "x"]) == 1.0
    assert mean_reciprocal_rank(["x", "y"], ["a"]) == 0.0
    assert mean_reciprocal_rank([], ["a"]) == 0.0


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        recall_at_k(["a"], ["a"], k=0)
    with pytest.raises(ValueError):
        precision_at_k(["a"], ["a"], k=-1)
