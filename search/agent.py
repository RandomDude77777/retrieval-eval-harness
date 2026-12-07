from __future__ import annotations

import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

from optimizer.beta_selection import ConfigPosterior, eliminate, prob_better
from pipeline.stages import PipelineConfig, Stage
from pipeline.validity import ValidationContext
from search import space as space_mod
from search.screen import (
    Outcomes,
    ScreenReport,
    interaction_effects,
    paired_effects,
    pooled_effects,
    qualitative_interactions,
)
from search.toggle import AblationPair, ablation_pairs

Evaluator = Callable[[PipelineConfig, "Sequence[int]"], list[bool]]

DEFAULT_FIRST_RUNG = 50

DEFAULT_ETA = 3


@dataclass(frozen=True)
class CorpusProfile:

    name: str
    n_documents: int
    n_chunks: int
    doc_chunk_counts: tuple[int, ...] = ()
    phrasing_divergence: float | None = None
    n_labels: int = 0
    label_granularity: str = "span"

    @property
    def median_doc_chunks(self) -> float:
        return statistics.median(self.doc_chunk_counts) if self.doc_chunk_counts else 0.0

    def trivial_fraction(self, k: int) -> float:
        """|{d : n_d <= k}| / |D|, where n_d is the chunk count of labelled document d.
        0.0 if there are no documents.
        """
        if not self.doc_chunk_counts:
            return 0.0
        trivial = sum(1 for n in self.doc_chunk_counts if n <= k)
        return trivial / len(self.doc_chunk_counts)


@dataclass(frozen=True)
class Decision:

    step: int
    rule: str
    summary: str
    evidence: dict = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def render(self) -> str:
        bits = ", ".join(f"{k}={v}" for k, v in sorted(self.evidence.items()))
        return f"[{self.step:02d}] {self.rule}: {self.summary}" + (f"  ({bits})" if bits else "")


class DecisionLog:
    def __init__(self) -> None:
        self._entries: list[Decision] = []

    def record(self, rule: str, summary: str, **evidence) -> Decision:
        entry = Decision(step=len(self._entries) + 1, rule=rule, summary=summary, evidence=evidence)
        self._entries.append(entry)
        return entry

    @property
    def entries(self) -> tuple[Decision, ...]:
        return tuple(self._entries)

    def render(self) -> str:
        return "\n".join(e.render() for e in self._entries)


@dataclass
class SearchOutcome:

    profile: CorpusProfile
    space: space_mod.SpaceReport
    screen: ScreenReport | None
    survivors: list[ConfigPosterior]
    eliminated: list[ConfigPosterior]
    log: DecisionLog
    inconclusive_reason: str | None = None
    stratification_required: str | None = None
    interactions: list = field(default_factory=list)
    outcomes: dict = field(default_factory=dict)
    query_order: list[int] = field(default_factory=list)

    def surviving_configs(self) -> list[PipelineConfig]:
        return [
            p.metadata["config"] for p in self.survivors if "config" in p.metadata
        ]

    @property
    def pipeline_resolved(self) -> bool:
        configs = self.surviving_configs()
        if not configs:
            return False
        return len({c.component_signature() for c in configs}) == 1

    @property
    def conclusive(self) -> bool:
        return self.inconclusive_reason is None and len(self.survivors) == 1

    @property
    def winner(self) -> PipelineConfig | None:
        if not self.conclusive:
            return None
        return self.survivors[0].metadata.get("config")

    @property
    def winning_pipeline(self) -> PipelineConfig | None:
        if self.inconclusive_reason is not None or not self.pipeline_resolved:
            return None
        return min(self.surviving_configs(), key=lambda c: c.candidate_depth)

    @property
    def cheapest_equal(self) -> PipelineConfig | None:
        from search.cost import cheapest_among_equals

        configs = self.surviving_configs()
        if len(configs) < 2:
            return None
        return cheapest_among_equals(configs, n_chunks=self.profile.n_chunks)

    def cost_recommendation(self) -> dict | None:
        from search.cost import savings_summary

        chosen = self.cheapest_equal
        if chosen is None:
            return None
        return savings_summary(
            chosen, self.surviving_configs(), n_chunks=self.profile.n_chunks
        )

    def summary(self) -> str:
        if self.stratification_required:
            return f"STRATIFY FIRST: {self.stratification_required}"
        if self.conclusive:
            return f"WINNER: {self.winner.label if self.winner else '?'}"
        pipeline = self.winning_pipeline
        if pipeline is not None:
            depths = sorted(c.candidate_depth for c in self.surviving_configs())
            return (
                f"PIPELINE RESOLVED: {pipeline.label} — components decided; "
                f"candidate_depth not separated across {depths}"
            )
        cheapest = self.cheapest_equal
        if cheapest is not None:
            n = len(self.survivors)
            return (
                f"NOT SEPARABLE ON QUALITY ({n} configurations tied) — "
                f"CHEAPEST EQUAL: {cheapest.label}"
            )
        return f"INCONCLUSIVE: {self.inconclusive_reason}"


R_TRIVIAL_REGIME = "R_TRIVIAL_REGIME"
R_LABEL_FLOOR = "R_LABEL_FLOOR"
R_SPACE_PRUNED = "R_SPACE_PRUNED"
R_WEAK_PRIOR = "R_WEAK_PRIOR"
R_SCREEN = "R_SCREEN"
R_DROP_HARMFUL = "R_DROP_HARMFUL"
R_ELIMINATE = "R_ELIMINATE"
R_NO_SEPARATION = "R_NO_SEPARATION"
R_DEPTH_UNRESOLVED = "R_DEPTH_UNRESOLVED"
R_RUNG = "R_RUNG"
R_INTERACTION = "R_INTERACTION"

MIN_LABELS_FOR_RANKING = 150

TRIVIAL_REGIME_THRESHOLD = 0.30


class ConfigurationSearch:

    def __init__(
        self,
        profile: CorpusProfile,
        ctx: ValidationContext,
        confidence: float = 0.95,
        depths: tuple[int, ...] = space_mod.DEFAULT_DEPTHS,
        stages: dict[Stage, list[str]] | None = None,
        first_rung: int = DEFAULT_FIRST_RUNG,
        eta: int = DEFAULT_ETA,
        seed: int = 0,
    ) -> None:
        self.profile = profile
        self.ctx = ctx
        self.confidence = confidence
        self.depths = depths
        self.stages = stages
        self.first_rung = first_rung
        self.eta = eta
        self.seed = seed
        self.log = DecisionLog()
        self._query_order: list[int] = []


    def _check_trivial_regime(self) -> str | None:
        if self.profile.label_granularity != "span":
            self.log.record(
                R_TRIVIAL_REGIME,
                "skipped: labels are document-level, so document size does not "
                "create the span-localization artifact this gate guards against",
                label_granularity=self.profile.label_granularity,
            )
            return None
        fraction = self.profile.trivial_fraction(self.ctx.k)
        if fraction > TRIVIAL_REGIME_THRESHOLD:
            reason = (
                f"{fraction:.0%} of labelled documents have <= k={self.ctx.k} chunks, so "
                f"top-k returns them essentially whole and they cannot be missed. A "
                f"blended recall@k over this label set is a composition artifact of "
                f"document sizes, not a measure of retrieval (docs/DIAGNOSTICS.md). "
                f"Report stratified by document size."
            )
            self.log.record(
                R_TRIVIAL_REGIME,
                "blended headline refused; stratification required",
                trivial_fraction=round(fraction, 3),
                k=self.ctx.k,
                threshold=TRIVIAL_REGIME_THRESHOLD,
            )
            return reason
        self.log.record(
            R_TRIVIAL_REGIME,
            "label set is mostly in the discriminating regime",
            trivial_fraction=round(fraction, 3),
            k=self.ctx.k,
        )
        return None

    def _check_label_floor(self) -> str | None:
        if self.profile.n_labels < MIN_LABELS_FOR_RANKING:
            reason = (
                f"{self.profile.n_labels} labels is below the measured floor of "
                f"{MIN_LABELS_FOR_RANKING} needed to distinguish configurations at all "
                f"(docs/DIAGNOSTICS.md reproduces the ARES finding and sharpens it to "
                f"~300 for this corpus). The search will report component effects and "
                f"required sample sizes, but will not name a winner."
            )
            self.log.record(
                R_LABEL_FLOOR,
                "below the label floor; winner-naming disabled",
                n_labels=self.profile.n_labels,
                floor=MIN_LABELS_FOR_RANKING,
            )
            return reason
        self.log.record(
            R_LABEL_FLOOR, "label count clears the floor", n_labels=self.profile.n_labels
        )
        return None

    def _note_weak_priors(self) -> None:
        divergence = self.profile.phrasing_divergence
        if divergence is not None and divergence >= 0.25:
            self.log.record(
                R_WEAK_PRIOR,
                "high phrasing divergence: weak prior that hyde underperforms here; "
                "logged as a prediction, NOT pruned",
                phrasing_divergence=round(divergence, 3),
            )


    def _rung_sizes(self, n_labels: int) -> list[int]:
        sizes: list[int] = []
        size = min(self.first_rung, n_labels)
        while size < n_labels:
            sizes.append(size)
            size = min(n_labels, size * self.eta)
        sizes.append(n_labels)
        return sizes

    def _run_rungs(
        self, evaluate: Evaluator, candidates: list[PipelineConfig]
    ) -> tuple[Outcomes, list[ConfigPosterior], list[ConfigPosterior]]:
        n_labels = max(1, self.profile.n_labels)
        order = list(range(n_labels))
        random.Random(self.seed).shuffle(order)
        self._query_order = order

        posteriors = {
            c.fingerprint(): ConfigPosterior(
                name=c.fingerprint(), metadata={"config": c, "label": c.label}
            )
            for c in candidates
        }
        outcomes: Outcomes = {c: [] for c in candidates}
        alive = list(candidates)
        eliminated: list[ConfigPosterior] = []
        evaluated_to = 0

        for rung, cumulative in enumerate(self._rung_sizes(n_labels), start=1):
            slice_indices = order[evaluated_to:cumulative]
            if not slice_indices:
                continue

            for config in alive:
                results = evaluate(config, slice_indices)
                outcomes[config].extend(results)
                posteriors[config.fingerprint()].update_many(results)
            evaluated_to = cumulative
            spent = sum(len(v) for v in outcomes.values())

            if len(alive) <= 1 or cumulative >= n_labels:
                self.log.record(
                    R_RUNG, f"rung {rung}: final",
                    queries_each=cumulative, alive=len(alive),
                    evaluations_spent=spent,
                )
                break

            survivors, dead = eliminate(
                [posteriors[c.fingerprint()] for c in alive], confidence=self.confidence
            )
            eliminated.extend(dead)
            survivor_configs = [p.metadata["config"] for p in survivors]
            self.log.record(
                R_RUNG,
                f"rung {rung}: {len(alive)} configs on {len(slice_indices)} new "
                f"queries, eliminated {len(dead)}",
                queries_each=cumulative, before=len(alive),
                after=len(survivor_configs), evaluations_spent=spent,
            )
            alive = survivor_configs

        brute_force = len(candidates) * n_labels
        spent = sum(len(v) for v in outcomes.values())
        self.log.record(
            R_RUNG, "successive elimination complete",
            evaluations_spent=spent, brute_force_would_be=brute_force,
            fraction_of_brute_force=f"{spent / max(1, brute_force):.1%}",
        )

        return (
            {c: o for c, o in outcomes.items() if o},
            [posteriors[c.fingerprint()] for c in alive],
            eliminated,
        )

    def run(
        self,
        evaluate: Evaluator,
        paired: bool = True,
        max_configs: int | None = None,
    ) -> SearchOutcome:
        stratify = self._check_trivial_regime()
        floor_reason = self._check_label_floor()
        self._note_weak_priors()

        report = space_mod.enumerate_space(self.ctx, depths=self.depths, stages=self.stages)
        self.log.record(
            R_SPACE_PRUNED,
            "validity pruning applied",
            enumerated=report.total_enumerated,
            valid=report.n_valid,
            rejected=report.n_rejected,
            index_builds=report.index_builds_required,
            by_constraint=report.rejections_by_constraint(),
        )

        if not report.valid:
            return SearchOutcome(
                profile=self.profile,
                space=report,
                screen=None,
                survivors=[],
                eliminated=[],
                log=self.log,
                inconclusive_reason="no configuration in the space is valid",
                stratification_required=stratify,
            )

        candidates = report.valid[:max_configs] if max_configs else report.valid

        outcomes, posteriors, eliminated_early = self._run_rungs(evaluate, candidates)
        candidates = [p.metadata["config"] for p in posteriors]
        if not candidates:
            return SearchOutcome(
                profile=self.profile, space=report, screen=None, survivors=[],
                eliminated=eliminated_early, log=self.log,
                inconclusive_reason="every candidate was eliminated",
                stratification_required=stratify,
                outcomes=outcomes, query_order=list(self._query_order),
            )

        pairs: list[AblationPair] = []
        if paired:
            for config in candidates:
                found, _refused = ablation_pairs(config, self.ctx)
                pairs.extend(p for p in found if p.without in outcomes)

        screen = (
            paired_effects(pairs, outcomes, self.confidence)
            if pairs
            else pooled_effects(outcomes, self.confidence)
        )
        interactions = qualitative_interactions(outcomes, self.confidence)
        if interactions:
            self.log.record(
                R_INTERACTION,
                "component effects that FLIP SIGN depending on another stage; "
                "their main effects in the screen are misleading, not just noisy",
                pairs=[f"{e.component} x {e.moderator.value}" for e in interactions],
            )

        self.log.record(
            R_SCREEN,
            f"component screen ({'paired' if pairs else 'pooled'})",
            effects=len(screen.effects),
            decisive=len(screen.decisive()),
            indistinguishable=len(screen.indistinguishable()),
        )

        harmful = {(e.stage, e.component) for e in screen.harmful()}
        if harmful:
            before = len(candidates)
            candidates = [
                c
                for c in candidates
                if not any(c.component_at(s) == name for s, name in harmful)
            ]
            self.log.record(
                R_DROP_HARMFUL,
                "dropped configs containing components the screen found harmful",
                components=sorted(f"{s.value}:{n}" for s, n in harmful),
                before=before,
                after=len(candidates),
            )
            if not candidates:
                return SearchOutcome(
                    profile=self.profile,
                    space=report,
                    screen=screen,
                    survivors=[],
                    eliminated=[],
                    log=self.log,
                    inconclusive_reason="every candidate contained a harmful component",
                    stratification_required=stratify,
                    outcomes=outcomes,
                    query_order=list(self._query_order),
                )

        posteriors = [p for p in posteriors if p.metadata["config"] in set(candidates)]
        survivors, dead = eliminate(posteriors, confidence=self.confidence)
        dead = dead + eliminated_early
        self.log.record(
            R_ELIMINATE,
            "successive elimination against the current leader",
            survivors=len(survivors),
            eliminated=len(dead),
            confidence=self.confidence,
        )

        inconclusive = floor_reason
        if inconclusive is None and len(survivors) > 1:
            surviving_configs = [
                p.metadata["config"] for p in survivors if "config" in p.metadata
            ]
            signatures = {c.component_signature() for c in surviving_configs}

            if len(signatures) == 1:
                depths = sorted(c.candidate_depth for c in surviving_configs)
                self.log.record(
                    R_DEPTH_UNRESOLVED,
                    "one pipeline survived at several depths; components decided, "
                    "candidate_depth not separated",
                    depths=depths,
                    survivors=len(survivors),
                )
            else:
                leader = max(survivors, key=lambda p: p.mean)
                runner = max(
                    (s for s in survivors if s is not leader), key=lambda p: p.mean
                )
                p = prob_better(leader, runner)
                inconclusive = (
                    f"{len(signatures)} distinct pipelines remain statistically "
                    f"indistinguishable; the leader beats the runner-up with "
                    f"probability only {p:.3f}, below the {self.confidence} required "
                    f"to assert an ordering."
                )
                self.log.record(
                    R_NO_SEPARATION,
                    "survivors not separated; refusing to name a winner",
                    distinct_pipelines=len(signatures),
                    survivors=len(survivors),
                    p_leader_beats_runner_up=round(p, 3),
                )

        return SearchOutcome(
            profile=self.profile,
            space=report,
            screen=screen,
            survivors=survivors,
            eliminated=dead,
            log=self.log,
            inconclusive_reason=inconclusive,
            stratification_required=stratify,
            interactions=interaction_effects(outcomes, self.confidence),
            outcomes=outcomes,
            query_order=list(self._query_order),
        )
