from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class ConfigPosterior:

    """Beta(α, β) posterior over a configuration's Bernoulli hit rate θ, under a
    uniform Beta(1, 1) prior: α = 1 + hits, β = 1 + misses, n = hits + misses.
    """
    name: str
    hits: int = 0
    misses: int = 0
    metadata: dict = field(default_factory=dict)

    @property
    def alpha(self) -> float:
        return 1.0 + self.hits

    @property
    def beta(self) -> float:
        return 1.0 + self.misses

    @property
    def n(self) -> int:
        return self.hits + self.misses

    @property
    def mean(self) -> float:
        """E[θ] = α / (α + β) = (hits + 1) / (n + 2)."""
        return self.alpha / (self.alpha + self.beta)

    def update(self, hit: bool) -> None:
        if hit:
            self.hits += 1
        else:
            self.misses += 1

    def update_many(self, outcomes: list[bool]) -> None:
        for o in outcomes:
            self.update(o)

    def credible_interval(self, mass: float = 0.95) -> tuple[float, float]:
        """Equal-tailed interval (F⁻¹((1 - mass)/2), F⁻¹((1 + mass)/2)), F the
        Beta(α, β) CDF, inverted by bisection.
        """
        lo_p = (1.0 - mass) / 2.0
        return (_beta_ppf(lo_p, self.alpha, self.beta),
                _beta_ppf(1.0 - lo_p, self.alpha, self.beta))


def prob_better(a: ConfigPosterior, b: ConfigPosterior, samples: int = 20000) -> float:
    """Monte Carlo estimate of P(θ_a > θ_b) for independent θ_a ~ Beta(α_a, β_a),
    θ_b ~ Beta(α_b, β_b), from `samples` paired draws with a fixed seed (0).
    """
    import numpy as np

    rng = np.random.default_rng(0)
    sa = rng.beta(a.alpha, a.beta, samples)
    sb = rng.beta(b.alpha, b.beta, samples)
    return float((sa > sb).mean())


def eliminate(
    configs: list[ConfigPosterior],
    confidence: float = 0.95,
    keep_min: int = 1,
) -> tuple[list[ConfigPosterior], list[ConfigPosterior]]:
    """Leader L = argmax posterior mean. Every c ≠ L with
    P(θ_L > θ_c) >= confidence is eliminated; the rest survive.

    If len(configs) <= keep_min, nothing is eliminated. If fewer than keep_min
    survive, eliminated configs are restored in the order they were eliminated
    until keep_min is reached. Returns (survivors, eliminated).
    """
    if len(configs) <= keep_min:
        return list(configs), []

    leader = max(configs, key=lambda c: c.mean)
    survivors, dead = [], []
    for c in configs:
        if c is leader:
            survivors.append(c)
            continue
        if prob_better(leader, c) >= confidence:
            dead.append(c)
        else:
            survivors.append(c)

    while len(survivors) < keep_min and dead:
        survivors.append(dead.pop(0))
    return survivors, dead


def successive_halving_schedule(
    n_configs: int, total_budget: int, eta: int = 2
) -> list[tuple[int, int]]:
    """N = n_configs, T = total_budget, η = eta.

        R  = ⌊log_η N⌋ + 1 rungs,   B = ⌊T / R⌋ per rung
        a₀ = N,   a_{i+1} = max(1, ⌊a_i / η⌋)
        rung i: (a_i, max(1, ⌊B / a_i⌋))

    Stops after the first rung with a_i <= 1. Returns [] if N < 1 or T < 1.
    """
    if n_configs < 1 or total_budget < 1:
        return []
    rungs = max(1, int(math.floor(math.log(n_configs, eta))) + 1)
    per_rung = max(1, total_budget // rungs)
    schedule = []
    alive = n_configs
    for _ in range(rungs):
        queries_each = max(1, per_rung // max(1, alive))
        schedule.append((alive, queries_each))
        if alive <= 1:
            break
        alive = max(1, alive // eta)
    return schedule


def _betacf(a: float, b: float, x: float, iterations: int = 200) -> float:
    """Continued fraction for the regularized incomplete beta function, evaluated
    by the modified Lentz method; stops when a term changes the value by less
    than 1e-12 or after `iterations` terms.
    """
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < tiny:
            d = tiny
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < tiny:
            d = tiny
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def beta_cdf(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function I_x(a, b), the Beta(a, b) CDF at x:

        I_x(a, b) = x^a (1-x)^b / (a · B(a, b)) · CF(a, b, x)       if x < (a+1)/(a+b+2)
        I_x(a, b) = 1 - I_{1-x}(b, a)                                otherwise

    0 for x <= 0 and 1 for x >= 1.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _beta_ppf(p: float, a: float, b: float, tol: float = 1e-8) -> float:
    """Quantile: the x in [0, 1] with I_x(a, b) = p, found by bisection to width
    `tol` (at most 200 steps).
    """
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if beta_cdf(mid, a, b) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2.0


def top_two_thompson(
    configs: list[ConfigPosterior], beta: float = 0.5, rng=None
) -> ConfigPosterior:
    """Top-two Thompson sampling (Russo, 2016). Draw θ_i ~ Beta(α_i, β_i) and let
    I = argmax_i θ_i. With probability `beta` return I. Otherwise redraw until
    the argmax J ≠ I and return J; after 100 redraws without one, return I.
    """
    import numpy as np

    if not configs:
        raise ValueError("no configurations to choose between")
    if len(configs) == 1:
        return configs[0]

    rng = rng if rng is not None else np.random.default_rng(0)

    def sample_argmax() -> int:
        draws = [rng.beta(c.alpha, c.beta) for c in configs]
        return int(np.argmax(draws))

    leader = sample_argmax()
    if rng.random() < beta:
        return configs[leader]

    for _ in range(100):
        challenger = sample_argmax()
        if challenger != leader:
            return configs[challenger]
    return configs[leader]


def allocate(
    configs: list[ConfigPosterior], budget: int, beta: float = 0.5, seed: int = 0
) -> dict[str, int]:
    """Counts of `budget` independent top_two_thompson draws against the fixed
    current posteriors, with rng = default_rng(seed). Σ counts = budget.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    counts: dict[str, int] = {c.name: 0 for c in configs}
    for _ in range(max(0, budget)):
        counts[top_two_thompson(configs, beta=beta, rng=rng).name] += 1
    return counts
