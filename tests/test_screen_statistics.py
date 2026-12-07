import random
import statistics

import pytest

from optimizer.beta_selection import beta_cdf
from pipeline.stages import NONE, PipelineConfig, Stage
from search.screen import (
    labels_needed,
    p_mean_positive,
    paired_effects,
    pooled_effects,
    student_t_cdf,
)
from search.toggle import AblationPair


def cfg(chunk="fixed_300_75", retrieve="dense", rerank=NONE):
    return PipelineConfig(chunk=chunk, retrieve=retrieve, rerank=rerank, candidate_depth=50)


@pytest.mark.parametrize(
    "t,dof,expected",
    [(2.042, 30, 0.975), (-2.042, 30, 0.025), (12.706, 1, 0.975), (0.0, 10, 0.5)],
)
def test_student_t_cdf_matches_tabulated_quantiles(t, dof, expected):
    assert student_t_cdf(t, dof) == pytest.approx(expected, abs=5e-4)


def test_student_t_approaches_the_normal_at_large_dof():
    assert student_t_cdf(1.96, 5000) == pytest.approx(0.975, abs=1e-3)


def pair_with(b, c, concordant=0):
    with_c, without = cfg(rerank="cross_encoder"), cfg()
    w = [True] * b + [False] * c + [True] * concordant
    wo = [False] * b + [True] * c + [True] * concordant
    pair = AblationPair(stage=Stage.RERANK, component="cross_encoder",
                        with_component=with_c, without=without)
    return pair, {with_c: w, without: wo}


def test_paired_p_helps_is_exact_mcnemar():
    pair, outcomes = pair_with(10, 4)
    effect = paired_effects([pair], outcomes).effects[0]
    assert effect.p_helps == pytest.approx(1 - beta_cdf(0.5, 11, 5), abs=1e-9)
    assert effect.p_helps == pytest.approx(0.9408, abs=1e-3)
    assert not effect.decisive


def test_paired_delta_is_on_the_recall_scale():
    pair, outcomes = pair_with(3, 1, concordant=32)
    effect = paired_effects([pair], outcomes).effects[0]
    assert effect.delta == pytest.approx(2 / 36)
    assert effect.n_questions == 36


def test_identical_configs_do_not_manufacture_evidence():
    outcomes = {}
    for i in range(9):
        outcomes[cfg(chunk="snap_300", retrieve=f"r{i}")] = [q < 19 for q in range(36)]
    for chunk in ("a", "b", "c", "d", "e"):
        for i in range(9):
            outcomes[cfg(chunk=chunk, retrieve=f"r{i}")] = [q < 17 for q in range(36)]

    snap = next(e for e in pooled_effects(outcomes).effects if e.component == "snap_300")
    assert snap.n_questions == 36
    assert snap.delta == pytest.approx(2 / 36)
    assert not snap.decisive


def test_duplicating_configs_does_not_change_the_verdict():
    base = {
        cfg(retrieve="lexical"): [q % 3 != 0 for q in range(40)],
        cfg(retrieve="dense"): [q % 4 != 0 for q in range(40)],
    }
    copies = {}
    for config, hits in base.items():
        for i in range(10):
            copies[cfg(chunk=f"c{i}", retrieve=config.retrieve)] = list(hits)
    p_once = next(e for e in pooled_effects(base).effects if e.component == "lexical").p_helps
    p_copies = next(
        e for e in pooled_effects(copies).effects if e.component == "lexical"
    ).p_helps
    assert p_copies == pytest.approx(p_once)


def test_labels_needed_is_a_paired_power_calculation():
    diffs = [1.0] * 6 + [-1.0] * 4
    z = statistics.NormalDist()
    expected = ((z.inv_cdf(0.95) + z.inv_cdf(0.8)) * statistics.stdev(diffs) / 0.2) ** 2
    assert labels_needed(diffs, 0.95) == pytest.approx(expected, abs=1)


def test_labels_needed_does_not_scale_with_the_number_of_configs():
    small = {cfg(retrieve="lexical"): [q % 2 == 0 for q in range(36)],
             cfg(retrieve="dense"): [q % 3 == 0 for q in range(36)]}
    big = {}
    for i in range(20):
        big[cfg(chunk=f"c{i}", retrieve="lexical")] = [q % 2 == 0 for q in range(36)]
        big[cfg(chunk=f"c{i}", retrieve="dense")] = [q % 3 == 0 for q in range(36)]
    n_small = next(e for e in pooled_effects(small).effects if e.component == "lexical")
    n_big = next(e for e in pooled_effects(big).effects if e.component == "lexical")
    assert n_small.required_n() == n_big.required_n()


def test_labels_needed_is_none_for_a_zero_effect():
    assert labels_needed([1.0, -1.0, 0.0, 0.0], 0.95) is None


def test_null_effect_is_rarely_called_decisive():
    rng = random.Random(0)
    decisive = 0
    trials = 300
    for _ in range(trials):
        difficulty = [rng.random() for _ in range(40)]
        outcomes = {}
        for chunk in ("a", "b"):
            for retrieve in ("dense", "lexical", "hybrid"):
                outcomes[cfg(chunk=chunk, retrieve=retrieve)] = [
                    rng.random() < 0.15 + 0.7 * d for d in difficulty
                ]
        effect = next(e for e in pooled_effects(outcomes).effects if e.component == "a")
        decisive += effect.decisive
    assert decisive / trials <= 0.15


def test_p_mean_positive_edge_cases():
    assert p_mean_positive([]) == 0.5
    assert p_mean_positive([1.0]) == 0.5
    assert p_mean_positive([0.0, 0.0, 0.0]) == 0.5
    assert p_mean_positive([1.0, 1.0, 1.0]) == 1.0
    assert p_mean_positive([-1.0, -1.0]) == 0.0


def test_elimination_does_not_change_what_a_contrast_compares():
    n_first, n_total = 50, 150
    outcomes = {
        cfg(retrieve="dense"): [q % 2 == 0 for q in range(n_first)],
        cfg(retrieve="dense", rerank="cross_encoder"): [True] * n_first,
        cfg(retrieve="lexical"): [True] * n_total,
        cfg(retrieve="lexical", rerank="cross_encoder"): [q % 2 == 0 for q in range(n_total)],
    }
    effect = next(e for e in pooled_effects(outcomes).effects if e.component == "cross_encoder")
    assert effect.n_questions == n_first
    assert effect.delta == pytest.approx(0.0)
    assert not effect.decisive
