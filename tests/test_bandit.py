import numpy as np
import pytest

from optimizer.beta_selection import ConfigPosterior, allocate, top_two_thompson


def posts():
    return [
        ConfigPosterior("leader", hits=44, misses=6),
        ConfigPosterior("challenger", hits=42, misses=8),
        ConfigPosterior("mediocre", hits=30, misses=20),
        ConfigPosterior("poor", hits=15, misses=35),
    ]


def test_budget_concentrates_on_the_contenders():
    plan = allocate(posts(), budget=400)
    contenders = plan["leader"] + plan["challenger"]
    assert contenders / 400 > 0.9
    assert plan["poor"] == 0


def test_it_beats_uniform_on_where_the_budget_goes():
    plan = allocate(posts(), budget=400)
    uniform = 400 / 4
    assert plan["challenger"] > uniform
    assert plan["mediocre"] < uniform


def test_leader_and_challenger_are_both_pulled():
    plan = allocate(posts(), budget=400)
    assert plan["leader"] > 0 and plan["challenger"] > 0


def test_beta_controls_leader_versus_challenger_split():
    high = allocate(posts(), budget=400, beta=0.9)
    low = allocate(posts(), budget=400, beta=0.1)
    assert high["leader"] > low["leader"]


def test_allocation_is_reproducible():
    assert allocate(posts(), 200, seed=7) == allocate(posts(), 200, seed=7)


def test_single_config_is_returned_unchanged():
    only = [ConfigPosterior("only", hits=5, misses=5)]
    assert top_two_thompson(only) is only[0]
    assert allocate(only, budget=10) == {"only": 10}


def test_empty_is_an_error_not_a_silent_none():
    with pytest.raises(ValueError, match="no configurations"):
        top_two_thompson([])


def test_zero_budget_allocates_nothing():
    assert sum(allocate(posts(), budget=0).values()) == 0


def test_separated_posteriors_do_not_hang():
    far = [
        ConfigPosterior("a", hits=500, misses=0),
        ConfigPosterior("b", hits=0, misses=500),
    ]
    rng = np.random.default_rng(0)
    assert top_two_thompson(far, beta=0.0, rng=rng).name in {"a", "b"}
