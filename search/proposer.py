from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from pipeline import registry
from pipeline.stages import INDEX_TIME, NONE, REQUIRED, PipelineConfig, Stage
from pipeline.validity import ValidationContext, validate
from search.agent import CorpusProfile

FULL_DEPTHS: tuple[int, ...] = (5, 50)
CHEAP_DEPTHS: tuple[int, ...] = (50,)


@dataclass
class Proposal:

    stages: dict[Stage, list[str]]
    depths: tuple[int, ...]
    excluded: list[tuple[str, str]] = field(default_factory=list)
    rationale: list[str] = field(default_factory=list)
    estimated_query_evaluations: int = 0
    estimated_llm_calls: int = 0

    @property
    def n_components(self) -> int:
        return sum(len([n for n in v if n != NONE]) for v in self.stages.values())

    def render(self) -> str:
        lines = ["proposed sweep"]
        for stage in Stage:
            names = self.stages.get(stage, [])
            shown = ", ".join(n for n in names if n != NONE) or "— off —"
            lines.append(f"  {stage.value:<16} {shown}")
        lines.append(f"  depths           {list(self.depths)}")
        lines.append("")
        for note in self.rationale:
            lines.append(f"  · {note}")
        if self.excluded:
            lines.append("")
            lines.append(f"  excluded ({len(self.excluded)}):")
            for name, reason in self.excluded:
                lines.append(f"    - {name}: {reason}")
        return "\n".join(lines)


@lru_cache(maxsize=None)
def _is_constructible(stage: Stage, name: str) -> str | None:
    from pipeline import registry as _r

    if name == NONE:
        return None
    component = _r.get(stage, name)
    if component.requires_llm:
        return None
    try:
        _r.build(stage, name)
    except Exception as exc:  # noqa: BLE001 - any failure is disqualifying
        text = str(exc).strip().splitlines()[0][:120] if str(exc).strip() else type(exc).__name__
        return f"cannot be constructed here — {text}"
    return None


def _would_validate(component: str, stage: Stage, ctx: ValidationContext) -> str | None:
    from search.space import AUGMENT_FANOUT
    from dataclasses import replace

    base = dict(chunk="fixed_300_75", retrieve="dense", candidate_depth=50)
    if stage in REQUIRED:
        base[stage.value] = component
    else:
        base[stage.value] = component
    config = PipelineConfig(**base)

    local = ctx
    fanout = AUGMENT_FANOUT.get(config.index_augment)
    if fanout:
        local = replace(ctx, attribution_fanout=fanout)

    result = validate(config, local)
    for violation in result.violations:
        if violation.stage is stage or component in violation.reason:
            return f"{violation.constraint} — {violation.reason[:110]}"
    return None


def propose(
    profile: CorpusProfile,
    ctx: ValidationContext,
    max_query_evaluations: int = 40_000,
    max_llm_calls: int = 0,
    max_per_stage: int | None = None,
    max_index_builds: float = 12.0,
) -> Proposal:
    excluded: list[tuple[str, str]] = []
    rationale: list[str] = []
    chosen: dict[Stage, list[str]] = {}

    for stage in Stage:
        keep: list[tuple[int, str]] = []
        for component in registry.for_stage(stage):
            name = component.name
            if name == NONE:
                continue

            if not component.implemented:
                excluded.append((name, "not implemented"))
                continue
            if component.requires_llm and not ctx.llm_available:
                excluded.append((name, "needs an API key; none available"))
                continue
            if component.requires_llm and max_llm_calls <= 0:
                excluded.append(
                    (name, "LLM component; raise max_llm_calls to include it")
                )
                continue
            refusal = _would_validate(name, stage, ctx)
            if refusal:
                excluded.append((name, refusal))
                continue
            broken = _is_constructible(stage, name)
            if broken:
                excluded.append((name, broken))
                continue

            keep.append((component.rung, name))

        keep.sort()
        names = [n for _, n in keep]
        if max_per_stage is not None and stage not in REQUIRED:
            dropped = names[max_per_stage:]
            names = names[:max_per_stage]
            for name in dropped:
                excluded.append((name, f"over max_per_stage={max_per_stage}"))

        if stage in REQUIRED:
            chosen[stage] = names or [
                registry.names_for_stage(stage, implemented_only=True)[0]
            ]
        else:
            chosen[stage] = [NONE] + names

    from search.agent import MIN_LABELS_FOR_RANKING

    if profile.n_labels < MIN_LABELS_FOR_RANKING:
        rationale.append(
            f"{profile.n_labels} labels is below the {MIN_LABELS_FOR_RANKING} floor "
            f"at which configurations become separable at all, so the sweep is "
            f"narrowed to a diagnostic one — a wide search here would cost full "
            f"price for a guaranteed 'cannot tell'"
        )
        for stage in Stage:
            keep_n = 2 if stage in REQUIRED else 1
            names = [n for n in chosen[stage] if n != NONE]
            for name in names[keep_n:]:
                excluded.append(
                    (name, f"below the {MIN_LABELS_FOR_RANKING}-label floor; "
                           f"diagnostic sweep only")
                )
            chosen[stage] = (
                names[:keep_n] if stage in REQUIRED else [NONE] + names[:keep_n]
            )

    depths = FULL_DEPTHS
    combos = 1
    for stage in Stage:
        combos *= max(1, len(chosen[stage]))

    def total(depth_count: int) -> int:
        c = 1
        for stage in Stage:
            c *= max(1, len(chosen[stage]))
        return c * depth_count * max(1, profile.n_labels)

    def index_builds(stages: dict[Stage, list[str]] | None = None) -> float:
        from search.cost import INDEX_WEIGHT

        stages = stages if stages is not None else chosen
        primitives = set(stages[Stage.RETRIEVE])
        if "hybrid" in primitives:
            primitives.discard("hybrid")
            primitives |= {"dense", "lexical"}
        per_retriever = sum(INDEX_WEIGHT.get(name, 1.0) for name in primitives)
        index_time_combos = max(1, len(stages[Stage.CHUNK])) * max(
            1, len(stages[Stage.INDEX_AUGMENT])
        )
        return index_time_combos * per_retriever

    def saving_if_removed(stage: Stage, name: str) -> float:
        trial = {st: list(names) for st, names in chosen.items()}
        trial[stage].remove(name)
        return index_builds() - index_builds(trial)

    while total(len(depths)) > max_query_evaluations or index_builds() > max_index_builds:
        if len(depths) > 1:
            depths = CHEAP_DEPTHS
            rationale.append("dropped the depth sweep to fit the budget")
            continue
        binding_index = index_builds() > max_index_builds
        trimmable = (INDEX_TIME | {Stage.RETRIEVE}) if binding_index else set(Stage)

        candidates = [
            (
                saving_if_removed(stage, name) if binding_index else 0.0,
                registry.get(stage, name).rung,
                1 if registry.get(stage, name).requires_llm else 0,
                stage.value,
                stage,
                name,
            )
            for stage in Stage
            if stage in trimmable
            for name in chosen[stage]
            if name != NONE
            and (len(chosen[stage]) > 2 if stage in REQUIRED else True)
        ]
        if binding_index:
            candidates = [c for c in candidates if c[0] > 0]
        if not candidates:
            rationale.append(
                "budget is below the smallest measurable sweep; running it anyway"
            )
            break
        _idx, rung, llm, _s, stage, name = max(candidates)
        chosen[stage].remove(name)
        billed = ", bills per query" if llm else ""
        excluded.append(
            (name, f"rung {rung}{billed}, dropped to fit the evaluation budget")
        )

    rationale.insert(
        0,
        f"{profile.n_labels:,} labels x {combos} combinations; budget "
        f"{max_query_evaluations:,} query-evaluations and {max_index_builds:g} "
        f"dense-build-equivalents of index cost (a dense build is ~65s; "
        f"splade is 7.2x that, lexical is free)",
    )
    if not ctx.llm_available:
        rationale.append("no API key: every LLM component pruned automatically")
    elif max_llm_calls <= 0:
        rationale.append(
            "LLM components excluded by budget, not by expectation — set "
            "max_llm_calls to test HyDE, CRAG, RankGPT, RAPTOR and the rest"
        )
    rationale.append(
        "nothing was excluded for being unlikely to help; a prior never prunes"
    )

    return Proposal(
        stages=chosen,
        depths=depths,
        excluded=sorted(excluded),
        rationale=rationale,
        estimated_query_evaluations=total(len(depths)),
        estimated_llm_calls=0,
    )
