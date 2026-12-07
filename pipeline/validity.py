from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from pipeline.stages import NONE, REQUIRED, PipelineConfig, Stage


class ConstraintKind(str, Enum):
    STRUCTURAL = "structural"
    THRESHOLD = "threshold"
    CAPABILITY = "capability"


@dataclass(frozen=True)
class ValidationContext:

    k: int = 5
    corpus_chunks: int | None = None
    llm_available: bool = False
    implemented: frozenset[str] = frozenset()
    llm_components: frozenset[str] = frozenset()
    offsetless_components: frozenset[str] = frozenset()
    max_attribution_fanout: float = 2.0
    attribution_fanout: float | None = None
    late_interaction_chunk_ceiling: int = 2_000


@dataclass(frozen=True)
class Violation:
    constraint: str
    kind: ConstraintKind
    reason: str
    stage: "Stage | None" = None
    repair: PipelineConfig | None = None


@dataclass
class ValidationResult:
    config: PipelineConfig
    violations: list[Violation] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.violations

    def of_kind(self, kind: ConstraintKind) -> list[Violation]:
        return [v for v in self.violations if v.kind is kind]

    @property
    def repairable(self) -> bool:
        return bool(self.violations) and all(v.repair is not None for v in self.violations)

    def explain(self) -> str:
        if self.valid:
            return f"VALID  {self.config.label}"
        lines = [f"INVALID  {self.config.label}"]
        for v in self.violations:
            lines.append(f"  [{v.kind.value}] {v.constraint}: {v.reason}")
            if v.repair is not None:
                lines.append(f"      repair -> {v.repair.label}")
        return "\n".join(lines)


S_REQUIRED_STAGES = "S_REQUIRED_STAGES"
S_IMPLEMENTED = "S_IMPLEMENTED"
S_OFFSETLESS_INDEX = "S_OFFSETLESS_INDEX"
T_DEPTH_AT_LEAST_K = "T_DEPTH_AT_LEAST_K"
T_DEPTH_WITHIN_CORPUS = "T_DEPTH_WITHIN_CORPUS"
T_RERANK_HEADROOM = "T_RERANK_HEADROOM"
T_VERIFY_HEADROOM = "T_VERIFY_HEADROOM"
T_LATE_INTERACTION_CEILING = "T_LATE_INTERACTION_CEILING"
T_RETRIEVAL_BUDGET = "T_RETRIEVAL_BUDGET"
C_LLM_AVAILABLE = "C_LLM_AVAILABLE"


def validate(config: PipelineConfig, ctx: ValidationContext) -> ValidationResult:
    result = ValidationResult(config=config)
    add = result.violations.append


    for stage in sorted(REQUIRED, key=lambda s: s.value):
        if config.component_at(stage) == NONE:
            add(
                Violation(
                    S_REQUIRED_STAGES,
                    ConstraintKind.STRUCTURAL,
                    f"stage '{stage.value}' is required and cannot be shadowed off; "
                    f"a pipeline with no {stage.value} step is not a pipeline",
                    stage=stage,
                )
            )

    if ctx.implemented:
        for stage, component in sorted(
            config.active().items(), key=lambda kv: kv[0].value
        ):
            if component not in ctx.implemented:
                add(
                    Violation(
                        S_IMPLEMENTED,
                        ConstraintKind.STRUCTURAL,
                        f"'{component}' at stage '{stage.value}' is declared in the "
                        f"registry but not implemented; it cannot be executed",
                        repair=config.with_component(stage, NONE)
                        if stage not in REQUIRED
                        else None,
                        stage=stage,
                    )
                )

    augment = config.index_augment
    if augment != NONE and augment in ctx.offsetless_components:
        add(
            Violation(
                S_OFFSETLESS_INDEX,
                ConstraintKind.STRUCTURAL,
                f"'{augment}' adds index entries with no character offsets into any "
                f"source document, so they can never satisfy covers_span(); recall@k "
                f"over this index is biased downward and is not comparable to a "
                f"non-augmented config. Needs leaf-attribution first",
                repair=config.with_component(Stage.INDEX_AUGMENT, NONE),
                stage=Stage.INDEX_AUGMENT,
            )
        )


    if config.candidate_depth < ctx.k:
        add(
            Violation(
                T_DEPTH_AT_LEAST_K,
                ConstraintKind.THRESHOLD,
                f"candidate_depth={config.candidate_depth} is below k={ctx.k}; "
                f"the pipeline cannot return k results",
                repair=_with_depth(config, ctx.k),
                stage=Stage.RETRIEVE,
            )
        )

    if config.rerank != NONE and config.candidate_depth < 2 * ctx.k:
        add(
            Violation(
                T_RERANK_HEADROOM,
                ConstraintKind.THRESHOLD,
                f"rerank='{config.rerank}' with candidate_depth="
                f"{config.candidate_depth} and k={ctx.k}: reordering k candidates and "
                f"taking the top k returns the same set, so recall@k cannot change "
                f"(only MRR can). This config is a guaranteed no-op for the decision "
                f"metric; needs candidate_depth >= {2 * ctx.k}",
                repair=_with_depth(config, 2 * ctx.k),
                stage=Stage.RERANK,
            )
        )

    if config.verify != NONE and config.candidate_depth <= ctx.k:
        add(
            Violation(
                T_VERIFY_HEADROOM,
                ConstraintKind.THRESHOLD,
                f"verify='{config.verify}' with candidate_depth="
                f"{config.candidate_depth} and k={ctx.k}: a verifier may only drop "
                f"candidates, and with no headroom above k a drop cannot be backfilled, "
                f"so recall@k can only fall. Needs candidate_depth > {ctx.k}",
                repair=_with_depth(config, ctx.k + 1),
                stage=Stage.VERIFY,
            )
        )

    if ctx.corpus_chunks is not None:
        if config.candidate_depth > ctx.corpus_chunks:
            add(
                Violation(
                    T_DEPTH_WITHIN_CORPUS,
                    ConstraintKind.THRESHOLD,
                    f"candidate_depth={config.candidate_depth} exceeds the corpus's "
                    f"{ctx.corpus_chunks} chunks; depth stops being a real variable",
                    repair=_with_depth(config, ctx.corpus_chunks),
                    stage=Stage.RETRIEVE,
                )
            )

        if (
            config.retrieve == "late_interaction"
            and ctx.corpus_chunks > ctx.late_interaction_chunk_ceiling
        ):
            add(
                Violation(
                    T_LATE_INTERACTION_CEILING,
                    ConstraintKind.THRESHOLD,
                    f"late_interaction is O(chunks x query_tokens x chunk_tokens) and is "
                    f"an unoptimized reference implementation validated only on "
                    f"document-scoped subsets; {ctx.corpus_chunks} chunks exceeds the "
                    f"{ctx.late_interaction_chunk_ceiling}-chunk ceiling. Needs PLAID-"
                    f"style indexing before it can run at corpus scale",
                    stage=Stage.RETRIEVE,
                )
            )

    if ctx.attribution_fanout is not None and ctx.attribution_fanout > ctx.max_attribution_fanout:
        add(
            Violation(
                T_RETRIEVAL_BUDGET,
                ConstraintKind.THRESHOLD,
                f"each retrieved entry stands in for {ctx.attribution_fanout:.1f} chunks "
                f"on average, above the {ctx.max_attribution_fanout:.1f} cap. recall@k "
                f"counts slots, so delivering more text per slot raises it without "
                f"retrieval improving — the comparison against a non-attributed config "
                f"is not like-for-like. Lower k, or reduce the fanout",
                stage=Stage.INDEX_AUGMENT,
            )
        )


    if not ctx.llm_available and ctx.llm_components:
        for stage, component in sorted(
            config.active().items(), key=lambda kv: kv[0].value
        ):
            if component in ctx.llm_components:
                add(
                    Violation(
                        C_LLM_AVAILABLE,
                        ConstraintKind.CAPABILITY,
                        f"'{component}' makes billed LLM calls and no API key is "
                        f"available in this environment",
                        repair=config.with_component(stage, NONE)
                        if stage not in REQUIRED
                        else None,
                        stage=stage,
                    )
                )

    return result


def _with_depth(config: PipelineConfig, depth: int) -> PipelineConfig:
    from dataclasses import replace

    return replace(config, candidate_depth=depth)


def repair(config: PipelineConfig, ctx: ValidationContext, max_passes: int = 4) -> PipelineConfig | None:
    current = config
    for _ in range(max_passes):
        result = validate(current, ctx)
        if result.valid:
            return current
        applied = False
        for violation in result.violations:
            if violation.repair is not None:
                current = violation.repair
                applied = True
                break
        if not applied:
            return None
    return current if validate(current, ctx).valid else None
