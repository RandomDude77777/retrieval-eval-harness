from optimizer.beta_selection import (
    ConfigPosterior,
    beta_cdf,
    eliminate,
    prob_better,
    successive_halving_schedule,
)


def test_posterior_mean_is_regularised_not_raw_rate():
    c = ConfigPosterior("a")
    c.update_many([True, True])
    assert c.mean == 3 / 4
    assert c.n == 2


def test_posterior_converges_to_empirical_rate_with_evidence():
    c = ConfigPosterior("a")
    c.update_many([True] * 300 + [False] * 300)
    assert abs(c.mean - 0.5) < 0.01


def test_credible_interval_narrows_as_evidence_grows():
    small = ConfigPosterior("small"); small.update_many([True] * 3 + [False] * 3)
    big = ConfigPosterior("big"); big.update_many([True] * 300 + [False] * 300)
    lo_s, hi_s = small.credible_interval()
    lo_b, hi_b = big.credible_interval()
    assert (hi_s - lo_s) > (hi_b - lo_b) * 3
    assert 0.0 <= lo_b < 0.5 < hi_b <= 1.0


def test_prob_better_is_symmetric_and_bounded():
    a = ConfigPosterior("a"); a.update_many([True] * 40 + [False] * 10)
    b = ConfigPosterior("b"); b.update_many([True] * 10 + [False] * 40)
    p = prob_better(a, b)
    assert p > 0.99
    assert abs(prob_better(b, a) - (1 - p)) < 0.02


def test_prob_better_is_uncertain_on_thin_evidence():
    a = ConfigPosterior("a"); a.update_many([True])
    b = ConfigPosterior("b"); b.update_many([False])
    assert 0.5 < prob_better(a, b) < 0.95


def test_eliminate_kills_clearly_dominated_configs():
    good = ConfigPosterior("good"); good.update_many([True] * 60 + [False] * 5)
    bad = ConfigPosterior("bad"); bad.update_many([True] * 5 + [False] * 60)
    survivors, dead = eliminate([good, bad])
    assert [c.name for c in survivors] == ["good"]
    assert [c.name for c in dead] == ["bad"]


def test_eliminate_keeps_everything_when_evidence_is_thin():
    a = ConfigPosterior("a"); a.update_many([True, False])
    b = ConfigPosterior("b"); b.update_many([False, True])
    survivors, dead = eliminate([a, b])
    assert len(survivors) == 2 and dead == []


def test_eliminate_respects_keep_min():
    good = ConfigPosterior("good"); good.update_many([True] * 60)
    bad = ConfigPosterior("bad"); bad.update_many([False] * 60)
    survivors, _ = eliminate([good, bad], keep_min=2)
    assert len(survivors) == 2


def test_schedule_concentrates_budget_on_survivors():
    sched = successive_halving_schedule(n_configs=16, total_budget=1000)
    assert len(sched) >= 2
    alive = [a for a, _ in sched]
    per = [q for _, q in sched]
    assert alive == sorted(alive, reverse=True)
    assert per[-1] > per[0]


def test_schedule_handles_degenerate_input():
    assert successive_halving_schedule(0, 100) == []
    assert successive_halving_schedule(5, 0) == []


def test_beta_cdf_matches_known_values():
    for x in (0.1, 0.5, 0.9):
        assert abs(beta_cdf(x, 1.0, 1.0) - x) < 1e-6
    assert beta_cdf(0.0, 2.0, 3.0) == 0.0
    assert beta_cdf(1.0, 2.0, 3.0) == 1.0
