from eval.metrics import (
    mean_recall_at_k,
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)

FIXTURE = [
    (["a", "b", "c"], "a"),
    (["x", "y", "z"], "z"),
    (["p", "q", "r"], "gold_not_present"),
]


def test_recall_at_k_hit_at_rank_1():
    assert recall_at_k(["a", "b", "c"], "a", k=1) == 1


def test_recall_at_k_hit_outside_k():
    assert recall_at_k(["x", "y", "z"], "z", k=1) == 0
    assert recall_at_k(["x", "y", "z"], "z", k=3) == 1


def test_recall_at_k_miss():
    assert recall_at_k(["p", "q", "r"], "gold_not_present", k=3) == 0


def test_mean_recall_at_1_on_fixture():
    assert mean_recall_at_k(FIXTURE, k=1) == 1 / 3


def test_mean_recall_at_3_on_fixture():
    assert mean_recall_at_k(FIXTURE, k=3) == 2 / 3


def test_reciprocal_rank_values():
    assert reciprocal_rank(["a", "b", "c"], "a") == 1.0
    assert reciprocal_rank(["x", "y", "z"], "z") == 1 / 3
    assert reciprocal_rank(["p", "q", "r"], "gold_not_present") == 0.0


def test_mean_reciprocal_rank_on_fixture():
    expected = (1.0 + (1 / 3) + 0.0) / 3
    assert mean_reciprocal_rank(FIXTURE) == expected


def test_mean_recall_at_k_rejects_empty_runs():
    try:
        mean_recall_at_k([], k=1)
        assert False, "expected ValueError on empty runs"
    except ValueError:
        pass


def test_recall_at_k_hits_via_either_valid_id():
    retrieved = ["a", "b", "c"]
    assert recall_at_k(retrieved, {"b", "z"}, k=3) == 1
    assert recall_at_k(retrieved, {"y", "z"}, k=3) == 0


def test_recall_at_k_multi_id_no_credit_for_extra_hits():
    assert recall_at_k(["a", "b", "c"], {"a", "b"}, k=3) == 1


def test_reciprocal_rank_uses_first_occurring_valid_id():
    retrieved = ["a", "b", "c"]
    assert reciprocal_rank(retrieved, {"a", "z"}) == 1.0
    assert reciprocal_rank(retrieved, {"b", "z"}) == 1 / 2
    assert reciprocal_rank(retrieved, {"y", "z"}) == 0.0


def test_single_string_gold_id_still_works_unchanged():
    assert recall_at_k(["a", "b", "c"], "a", k=1) == 1
    assert reciprocal_rank(["a", "b", "c"], "a") == 1.0
