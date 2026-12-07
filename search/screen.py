from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

from optimizer.beta_selection import ConfigPosterior, beta_cdf
from pipeline.stages import NONE, PipelineConfig, Stage
from search.toggle import AblationPair

Outcomes = dict[PipelineConfig, list[bool]]

PLANNING_POWER = 0.8

MAX_REQUIRED_N = 1_000_000


def student_t_cdf(t: float, dof: int) -> float:
    """CDF of Student's t with ν = dof:

        x = ν / (ν + t²),   P(T <= t) = 1 - I_x(ν/2, 1/2) / 2   for t >= 0

    and I_x(ν/2, 1/2) / 2 for t < 0. Returns 0.5 at t = 0; raises ValueError
    if ν <= 0.
    """
    if dof <= 0:
        raise ValueError("Student's t needs at least one degree of freedom")
    if t == 0:
        return 0.5
    x = dof / (dof + t * t)
    tail = 0.5 * beta_cdf(x, dof / 2.0, 0.5)
    return 1.0 - tail if t > 0 else tail


def p_mean_positive(differences: list[float] | tuple[float, ...]) -> float:
    """P(μ > 0) for the mean μ of a paired sample under the non-informative prior,
    where μ | data ~ m + (s / sqrt(n)) · T_{n-1}:

        P(μ > 0) = F_{T, n-1}(m · sqrt(n) / s)

    m and s are the sample mean and standard deviation. Returns 0.5 if n < 2.
    If s = 0 it returns 1, 0 or 0.5 by the sign of m.
    """
    n = len(differences)
    if n < 2:
        return 0.5
    m = statistics.fmean(differences)
    s = statistics.stdev(differences)
    if s == 0.0:
        return 1.0 if m > 0 else (0.0 if m < 0 else 0.5)
    return student_t_cdf(m * math.sqrt(n) / s, n - 1)


def labels_needed(
    differences: list[float] | tuple[float, ...],
    confidence: float,
    power: float = PLANNING_POWER,
) -> int | None:
    """Paired-design sample size with mean difference m and standard deviation s
    fixed at their observed values:

        n = ⌈((Φ⁻¹(confidence) + Φ⁻¹(power)) · s / |m|)²⌉,   at least 2

    Returns None if fewer than 2 differences, m = 0, or n > MAX_REQUIRED_N.
    Returns 2 if s = 0.
    """
    n = len(differences)
    if n < 2:
        return None
    m = statistics.fmean(differences)
    if m == 0.0:
        return None
    s = statistics.stdev(differences)
    if s == 0.0:
        return 2
    z = statistics.NormalDist()
    needed = ((z.inv_cdf(confidence) + z.inv_cdf(power)) * s / abs(m)) ** 2
    if needed > MAX_REQUIRED_N:
        return None
    return max(2, math.ceil(needed))


def per_question_differences(
    outcomes: Outcomes,
    with_configs: list[PipelineConfig],
    without_configs: list[PipelineConfig],
) -> tuple[float, ...]:
    """For each question j < J, where J is the shortest outcome list among all
    configs in W ∪ W':

        d_j = mean_{c ∈ W} y_{c,j} - mean_{c ∈ W'} y_{c,j},   y ∈ {0, 1}
    """
    configs = (*with_configs, *without_configs)
    common = min((len(outcomes.get(c, ())) for c in configs), default=0)
    diffs: list[float] = []
    for j in range(common):
        with_hits = [outcomes[c][j] for c in with_configs]
        without_hits = [outcomes[c][j] for c in without_configs]
        diffs.append(sum(with_hits) / len(with_hits) - sum(without_hits) / len(without_hits))
    return tuple(diffs)


@dataclass(frozen=True)
class BalanceCheck:

    """For each other stage s, the total-variation distance between the
    component mixes P_W and P_W' of the two pools:

        TV_s = ½ · Σ_x |P_W(x) - P_W'(x)|,   in [0, 1]

    Stages with fewer than two components in total are skipped.
    balanced iff max_s TV_s <= 0.25.
    """
    per_stage: dict[Stage, float]

    @property
    def worst(self) -> float:
        return max(self.per_stage.values(), default=0.0)

    @property
    def balanced(self) -> bool:
        return self.worst <= 0.25


@dataclass
class ComponentEffect:

    stage: Stage
    component: str
    estimator: str
    with_post: ConfigPosterior
    without_post: ConfigPosterior
    p_helps: float
    confidence: float
    balance: BalanceCheck | None = None
    n_informative: int = 0
    differences: tuple[float, ...] = ()

    @property
    def n_questions(self) -> int:
        return len(self.differences)

    @property
    def delta(self) -> float:
        """mean_j d_j over the per-question differences; if there are none,
        E[θ_with] - E[θ_without] from the display posteriors.
        """
        if self.differences:
            return statistics.fmean(self.differences)
        return self.with_post.mean - self.without_post.mean

    @property
    def decisive(self) -> bool:
        """False if a balance check exists and is not balanced. Otherwise
        p_helps >= confidence or p_helps <= 1 - confidence.
        """
        if self.balance is not None and not self.balance.balanced:
            return False
        return self.p_helps >= self.confidence or self.p_helps <= 1.0 - self.confidence

    @property
    def verdict(self) -> str:
        if not self.decisive:
            if self.balance is not None and not self.balance.balanced:
                return "CONFOUNDED"
            return "INDISTINGUISHABLE"
        return "HELPS" if self.p_helps >= self.confidence else "HURTS"

    def required_n(self) -> int | None:
        if self.decisive:
            return None
        return labels_needed(self.differences, self.confidence)


@dataclass
class ScreenReport:
    effects: list[ComponentEffect] = field(default_factory=list)
    constant_stages: list[Stage] = field(default_factory=list)

    def decisive(self) -> list[ComponentEffect]:
        return [e for e in self.effects if e.decisive]

    def indistinguishable(self) -> list[ComponentEffect]:
        return [e for e in self.effects if not e.decisive]

    def helpful(self) -> list[ComponentEffect]:
        return [e for e in self.decisive() if e.verdict == "HELPS"]

    def harmful(self) -> list[ComponentEffect]:
        return [e for e in self.decisive() if e.verdict == "HURTS"]

    def sorted_effects(self) -> list[ComponentEffect]:
        return sorted(
            self.effects, key=lambda e: (-abs(e.delta), e.stage.value, e.component)
        )


def _pool(outcomes: Outcomes, configs: list[PipelineConfig], name: str) -> ConfigPosterior:
    post = ConfigPosterior(name)
    for config in configs:
        post.update_many(outcomes.get(config, []))
    return post


def _mix(configs: list[PipelineConfig], stage: Stage) -> dict[str, float]:
    if not configs:
        return {}
    counts: dict[str, int] = {}
    for config in configs:
        name = config.component_at(stage)
        counts[name] = counts.get(name, 0) + 1
    total = len(configs)
    return {name: count / total for name, count in counts.items()}


def _balance(
    with_configs: list[PipelineConfig], without_configs: list[PipelineConfig], skip: Stage
) -> BalanceCheck:
    per_stage: dict[Stage, float] = {}
    for stage in Stage:
        if stage is skip:
            continue
        mix_a = _mix(with_configs, stage)
        mix_b = _mix(without_configs, stage)
        names = set(mix_a) | set(mix_b)
        if len(names) < 2:
            continue
        tv = 0.5 * sum(abs(mix_a.get(n, 0.0) - mix_b.get(n, 0.0)) for n in names)
        per_stage[stage] = tv
    return BalanceCheck(per_stage=per_stage)


def pooled_effects(
    outcomes: Outcomes, confidence: float = 0.95
) -> ScreenReport:
    """For every stage with at least two components, and every component x ≠ NONE
    at that stage: W = configs using x, W' = all others,
    d = per_question_differences(W, W'), p_helps = p_mean_positive(d).
    """
    configs = sorted(outcomes)
    report = ScreenReport()

    for stage in Stage:
        names = sorted({c.component_at(stage) for c in configs})
        if len(names) < 2:
            report.constant_stages.append(stage)
            continue

        for name in names:
            if name == NONE:
                continue
            with_configs = [c for c in configs if c.component_at(stage) == name]
            without_configs = [c for c in configs if c.component_at(stage) != name]
            if not with_configs or not without_configs:
                continue

            differences = per_question_differences(outcomes, with_configs, without_configs)
            if not differences:
                continue

            report.effects.append(
                ComponentEffect(
                    stage=stage,
                    component=name,
                    estimator="pooled",
                    with_post=_pool(outcomes, with_configs, f"with:{name}"),
                    without_post=_pool(outcomes, without_configs, f"without:{name}"),
                    p_helps=p_mean_positive(differences),
                    confidence=confidence,
                    balance=_balance(with_configs, without_configs, stage),
                    differences=differences,
                )
            )

    return report


def paired_effects(
    pairs: list[AblationPair], outcomes: Outcomes, confidence: float = 0.95
) -> ScreenReport:
    """For an ablation pair with aligned outcomes y_with, y_without:

        b = #{j : y_with,j = 1, y_without,j = 0}
        c = #{j : y_with,j = 0, y_without,j = 1}
        φ ~ Beta(1 + b, 1 + c),   p_helps = P(φ > ½) = 1 - I_½(1 + b, 1 + c)
        d_j = y_with,j - y_without,j

    Raises ValueError if the two outcome lists differ in length.
    """
    report = ScreenReport()

    for pair in sorted(pairs, key=lambda p: (p.stage.value, p.component)):
        with_outcomes = outcomes.get(pair.with_component)
        without_outcomes = outcomes.get(pair.without)
        if not with_outcomes or not without_outcomes:
            continue
        if len(with_outcomes) != len(without_outcomes):
            raise ValueError(
                f"paired analysis needs the same queries on both sides of the "
                f"ablation; got {len(with_outcomes)} vs {len(without_outcomes)} for "
                f"{pair.component} at {pair.stage.value}"
            )

        only_with = sum(1 for a, b in zip(with_outcomes, without_outcomes) if a and not b)
        only_without = sum(1 for a, b in zip(with_outcomes, without_outcomes) if b and not a)

        with_post = ConfigPosterior(f"with:{pair.component}", hits=only_with, misses=only_without)
        without_post = ConfigPosterior(
            f"without:{pair.component}", hits=only_without, misses=only_with
        )

        report.effects.append(
            ComponentEffect(
                stage=pair.stage,
                component=pair.component,
                estimator="paired",
                with_post=with_post,
                without_post=without_post,
                p_helps=1.0 - beta_cdf(0.5, 1.0 + only_with, 1.0 + only_without),
                confidence=confidence,
                balance=None,
                n_informative=only_with + only_without,
                differences=tuple(
                    float(a) - float(b) for a, b in zip(with_outcomes, without_outcomes)
                ),
            )
        )

    return report


@dataclass(frozen=True)
class Contrast:

    differences: tuple[float, ...]

    @property
    def n(self) -> int:
        return len(self.differences)

    @property
    def delta(self) -> float:
        return statistics.fmean(self.differences) if self.differences else 0.0

    @property
    def p_helps(self) -> float:
        return p_mean_positive(self.differences)


@dataclass
class InteractionEffect:

    stage: Stage
    component: str
    moderator: Stage
    per_level: dict[str, Contrast]
    confidence: float

    def delta_at(self, level: str) -> float:
        return self.per_level[level].delta

    def p_helps_at(self, level: str) -> float:
        return self.per_level[level].p_helps

    @property
    def qualitative(self) -> bool:
        """True iff some moderator level has δ > 0 and another has δ < 0."""
        deltas = [self.delta_at(level) for level in self.per_level]
        return any(d > 0 for d in deltas) and any(d < 0 for d in deltas)

    @property
    def decisive_levels(self) -> list[str]:
        out = []
        for level in sorted(self.per_level):
            p = self.p_helps_at(level)
            if p >= self.confidence or p <= 1.0 - self.confidence:
                out.append(level)
        return out

    @property
    def spread(self) -> float:
        """max_ℓ δ_ℓ - min_ℓ δ_ℓ over moderator levels ℓ; 0 if there is one level."""
        deltas = [self.delta_at(level) for level in self.per_level]
        return max(deltas) - min(deltas) if len(deltas) > 1 else 0.0

    def render(self) -> str:
        parts = [
            f"{level}: {self.delta_at(level):+.3f} (P={self.p_helps_at(level):.2f})"
            for level in sorted(self.per_level)
        ]
        flag = "  <-- SIGN FLIPS" if self.qualitative else ""
        return (
            f"{self.component} x {self.moderator.value}  "
            + " | ".join(parts)
            + flag
        )


def interaction_effects(
    outcomes: Outcomes, confidence: float = 0.95, min_per_cell: int = 20
) -> list[InteractionEffect]:
    """For each component x ≠ NONE at stage s, and each other stage M with at
    least two levels: for each level ℓ, restrict to configs with M = ℓ and take
    the contrast d = per_question_differences(W_ℓ, W'_ℓ). Levels with fewer
    than `min_per_cell` questions are dropped. A pair is kept if at least two
    levels remain. Sorted by spread, descending.
    """
    configs = sorted(outcomes)
    found: list[InteractionEffect] = []

    for stage in Stage:
        names = sorted({c.component_at(stage) for c in configs})
        if len(names) < 2:
            continue
        for name in names:
            if name == NONE:
                continue
            for moderator in Stage:
                if moderator is stage:
                    continue
                levels = sorted({c.component_at(moderator) for c in configs})
                if len(levels) < 2:
                    continue

                per_level: dict[str, Contrast] = {}
                for level in levels:
                    cell = [c for c in configs if c.component_at(moderator) == level]
                    with_c = [c for c in cell if c.component_at(stage) == name]
                    without_c = [c for c in cell if c.component_at(stage) != name]
                    if not with_c or not without_c:
                        continue
                    contrast = Contrast(per_question_differences(outcomes, with_c, without_c))
                    if contrast.n < min_per_cell:
                        continue
                    per_level[level] = contrast

                if len(per_level) >= 2:
                    found.append(
                        InteractionEffect(
                            stage=stage,
                            component=name,
                            moderator=moderator,
                            per_level=per_level,
                            confidence=confidence,
                        )
                    )

    return sorted(found, key=lambda e: (-e.spread, e.stage.value, e.component))


def qualitative_interactions(
    outcomes: Outcomes, confidence: float = 0.95, min_per_cell: int = 20
) -> list[InteractionEffect]:
    return [
        e
        for e in interaction_effects(outcomes, confidence, min_per_cell)
        if e.qualitative
    ]
