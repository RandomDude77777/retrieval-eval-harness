from __future__ import annotations

from dataclasses import dataclass, field
from dataclasses import replace
from itertools import product

from pipeline import registry
from pipeline.stages import NONE, PipelineConfig, Stage
from pipeline.validity import ValidationContext, ValidationResult, validate

DEFAULT_DEPTHS: tuple[int, ...] = (5, 10, 25, 50, 100)


@dataclass
class SpaceReport:

    total_enumerated: int = 0
    valid: list[PipelineConfig] = field(default_factory=list)
    rejected: list[ValidationResult] = field(default_factory=list)

    @property
    def n_valid(self) -> int:
        return len(self.valid)

    @property
    def n_rejected(self) -> int:
        return len(self.rejected)

    def rejections_by_constraint(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for result in self.rejected:
            for name in sorted({v.constraint for v in result.violations}):
                counts[name] = counts.get(name, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def index_groups(self) -> dict[tuple[str, str], list[PipelineConfig]]:
        groups: dict[tuple[str, str], list[PipelineConfig]] = {}
        for config in self.valid:
            groups.setdefault(config.index_signature(), []).append(config)
        return dict(sorted(groups.items()))

    @property
    def index_builds_required(self) -> int:
        return len(self.index_groups())


def default_context(
    k: int = 5,
    corpus_chunks: int | None = None,
    llm_available: bool | None = None,
) -> ValidationContext:
    import os

    if llm_available is None:
        llm_available = bool(os.environ.get("ANTHROPIC_API_KEY"))

    return ValidationContext(
        k=k,
        corpus_chunks=corpus_chunks,
        llm_available=llm_available,
        implemented=registry.implemented_names(),
        llm_components=registry.llm_component_names(),
        offsetless_components=registry.offsetless_component_names(),
    )


AUGMENT_FANOUT: dict[str, float] = {
    "parent_expansion_2": 2.0,
    "parent_expansion_8": 8.0,
    "raptor": 8.0,
}


def enumerate_space(
    ctx: ValidationContext,
    depths: tuple[int, ...] = DEFAULT_DEPTHS,
    stages: dict[Stage, list[str]] | None = None,
    include_unimplemented: bool = False,
) -> SpaceReport:
    if stages is None:
        stages = {
            stage: registry.names_for_stage(
                stage, implemented_only=not include_unimplemented
            )
            for stage in Stage
        }

    report = SpaceReport()

    ordered_stages = [
        Stage.CHUNK,
        Stage.INDEX_AUGMENT,
        Stage.QUERY_TRANSFORM,
        Stage.RETRIEVE,
        Stage.RERANK,
        Stage.VERIFY,
    ]
    choices = [stages.get(stage, [NONE]) for stage in ordered_stages]

    for combo in product(*choices):
        assignment = dict(zip(ordered_stages, combo))
        for depth in depths:
            config = PipelineConfig(
                chunk=assignment[Stage.CHUNK],
                index_augment=assignment[Stage.INDEX_AUGMENT],
                query_transform=assignment[Stage.QUERY_TRANSFORM],
                retrieve=assignment[Stage.RETRIEVE],
                rerank=assignment[Stage.RERANK],
                verify=assignment[Stage.VERIFY],
                candidate_depth=depth,
            )
            report.total_enumerated += 1
            fanout = AUGMENT_FANOUT.get(config.index_augment)
            result = validate(
                config, replace(ctx, attribution_fanout=fanout) if fanout else ctx
            )
            if result.valid:
                report.valid.append(config)
            else:
                report.rejected.append(result)

    return report


def components_in_play(configs: list[PipelineConfig]) -> dict[Stage, list[str]]:
    seen: dict[Stage, set[str]] = {stage: set() for stage in Stage}
    for config in configs:
        for stage, name in config.components().items():
            seen[stage].add(name)
    return {stage: sorted(names) for stage, names in seen.items() if names}


def contrastable_stages(configs: list[PipelineConfig]) -> list[Stage]:
    return [
        stage
        for stage, names in components_in_play(configs).items()
        if len(names) >= 2
    ]
