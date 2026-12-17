"""Edge cases: empty inputs must score 0, never crash or inflate."""

from evalguard.metrics import mean_reciprocal_rank, precision_at_k, recall_at_k


def test_empty_retrieval_scores_zero():
    assert recall_at_k([], ["doc-1"], k=3) == 0.0
    assert precision_at_k([], ["doc-1"], k=3) == 0.0
    assert mean_reciprocal_rank([], ["doc-1"]) == 0.0


def test_empty_expected_scores_zero():
    assert recall_at_k(["doc-1"], [], k=3) == 0.0
    assert mean_reciprocal_rank(["doc-1"], []) == 0.0


def test_duplicate_retrievals_do_not_inflate_recall():
    assert recall_at_k(["doc-1", "doc-1"], ["doc-1", "doc-2"], k=2) == 0.5
