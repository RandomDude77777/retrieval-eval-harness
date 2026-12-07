from __future__ import annotations

from dataclasses import dataclass

from pipeline.stages import NONE, REQUIRED, SHADOWABLE, PipelineConfig, Stage
from pipeline.validity import ValidationContext, validate


@dataclass(frozen=True)
class ToggleRefused:

    config: PipelineConfig
    stage: Stage
    reason: str

    def __bool__(self) -> bool:
        return False


@dataclass(frozen=True)
class AblationPair:

    stage: Stage
    component: str
    with_component: PipelineConfig
    without: PipelineConfig

    def __post_init__(self) -> None:
        differences = [
            s
            for s, name in self.with_component.components().items()
            if name != self.without.component_at(s)
        ]
        if differences != [self.stage]:
            raise ValueError(
                f"an ablation pair must differ at exactly one stage; this pair "
                f"differs at {[s.value for s in differences]}"
            )
        if self.with_component.candidate_depth != self.without.candidate_depth:
            raise ValueError(
                "an ablation pair must hold candidate_depth fixed; otherwise the "
                "measured delta confounds the component with the depth"
            )


def shadow(
    config: PipelineConfig, stage: Stage, ctx: ValidationContext
) -> PipelineConfig | ToggleRefused:
    if stage in REQUIRED:
        return ToggleRefused(
            config,
            stage,
            f"'{stage.value}' is a required stage; a pipeline without it is not a "
            f"pipeline, so there is no ablation to measure",
        )

    if config.component_at(stage) == NONE:
        return ToggleRefused(
            config, stage, f"'{stage.value}' is already off; nothing to shadow"
        )

    shadowed = config.with_component(stage, NONE)
    result = validate(shadowed, ctx)
    if not result.valid:
        reasons = "; ".join(v.reason for v in result.violations)
        return ToggleRefused(
            config,
            stage,
            f"shadowing '{stage.value}' produces an invalid config: {reasons}",
        )
    return shadowed


def restore(
    config: PipelineConfig, stage: Stage, component: str, ctx: ValidationContext
) -> PipelineConfig | ToggleRefused:
    if component == NONE:
        return ToggleRefused(
            config, stage, "restore needs a component name, not NONE; use shadow()"
        )

    restored = config.with_component(stage, component)
    result = validate(restored, ctx)
    if not result.valid:
        reasons = "; ".join(v.reason for v in result.violations)
        repairable = result.repairable
        hint = " (repairable — see validity.repair)" if repairable else ""
        return ToggleRefused(
            config,
            stage,
            f"restoring '{component}' at '{stage.value}' is invalid: {reasons}{hint}",
        )
    return restored


def ablation_pairs(
    config: PipelineConfig, ctx: ValidationContext
) -> tuple[list[AblationPair], list[ToggleRefused]]:
    pairs: list[AblationPair] = []
    refusals: list[ToggleRefused] = []

    for stage in sorted(SHADOWABLE, key=lambda s: s.value):
        component = config.component_at(stage)
        if component == NONE:
            continue
        outcome = shadow(config, stage, ctx)
        if isinstance(outcome, ToggleRefused):
            refusals.append(outcome)
            continue
        pairs.append(
            AblationPair(
                stage=stage,
                component=component,
                with_component=config,
                without=outcome,
            )
        )

    return pairs, refusals
