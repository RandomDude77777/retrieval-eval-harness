from __future__ import annotations

from pipeline.stages import INDEX_TIME, NONE, REQUIRED, PipelineConfig, Stage
from pipeline.validity import ValidationContext, validate

_ACTIVE = "[*]"
_SHADOWED = "[ ]"
_VIOLATED = "[!]"

_STAGE_ORDER = (
    Stage.CHUNK,
    Stage.INDEX_AUGMENT,
    Stage.QUERY_TRANSFORM,
    Stage.RETRIEVE,
    Stage.RERANK,
    Stage.VERIFY,
)


def render_config(
    config: PipelineConfig, ctx: ValidationContext | None = None, width: int = 74
) -> str:
    result = validate(config, ctx) if ctx is not None else None
    violated_stages: set[Stage] = set()
    if result is not None and not result.valid:
        violated_stages = {v.stage for v in result.violations if v.stage is not None}

    inner = width - 2
    lines: list[str] = []
    add = lines.append

    def row(content: str) -> None:
        add("│" + content[:inner].ljust(inner) + "│")

    title = f" {config.label} "
    add("┌" + title.center(inner, "─") + "┐")

    for i, stage in enumerate(_STAGE_ORDER):
        component = config.component_at(stage)
        if stage in violated_stages:
            marker = _VIOLATED
        elif component == NONE:
            marker = _SHADOWED
        else:
            marker = _ACTIVE

        required = "required" if stage in REQUIRED else "optional"
        timing = "(i)" if stage in INDEX_TIME else ""
        shown = component if component != NONE else "— shadowed —"

        row(f" {marker} {stage.value:<16} {timing:<3} {shown:<26}{required:>9} ")
        if i < len(_STAGE_ORDER) - 1:
            row("     │")

    add("├" + "─" * inner + "┤")
    row(
        f" candidate_depth = {config.candidate_depth:<6}"
        f"fingerprint = {config.fingerprint()}"
    )
    add("└" + "─" * inner + "┘")

    if result is not None:
        if result.valid:
            add("VALID")
        else:
            add("INVALID")
            for violation in result.violations:
                add(f"  [!] {violation.constraint} ({violation.kind.value})")
                for chunk in _wrap(violation.reason, width - 8):
                    add(f"      {chunk}")
                if violation.repair is not None:
                    add(f"      repair -> {violation.repair.label}")

    return "\n".join(lines)


def render_space(report, top_constraints: int = 6) -> str:
    from search.space import SpaceReport

    if not isinstance(report, SpaceReport):  # pragma: no cover - defensive
        raise TypeError("render_space expects a search.space.SpaceReport")

    lines: list[str] = []
    add = lines.append

    add("configuration space")
    add(
        f"├─ enumerated      {report.total_enumerated:,}"
    )
    add(f"├─ valid           {report.n_valid:,}")
    add(f"├─ rejected        {report.n_rejected:,}")
    add(f"└─ index builds    {report.index_builds_required}")
    add("")

    options: dict[Stage, dict[str, int]] = {stage: {} for stage in _STAGE_ORDER}
    for config in report.valid:
        for stage, name in config.components().items():
            options[stage][name] = options[stage].get(name, 0) + 1

    add("surviving options per stage")
    for i, stage in enumerate(_STAGE_ORDER):
        last_stage = i == len(_STAGE_ORDER) - 1
        stem = "└─" if last_stage else "├─"
        timing = " (i)" if stage in INDEX_TIME else ""
        add(f"{stem} {stage.value}{timing}")
        entries = sorted(options[stage].items(), key=lambda kv: (-kv[1], kv[0]))
        pad = "   " if last_stage else "│  "
        if not entries:
            add(f"{pad}└─ (none survived)")
            continue
        for j, (name, count) in enumerate(entries):
            leaf = "└─" if j == len(entries) - 1 else "├─"
            shown = name if name != NONE else "— off —"
            add(f"{pad}{leaf} {shown:<24} {count:>6,} configs")

    rejections = report.rejections_by_constraint()
    if rejections:
        add("")
        add("top rejection causes")
        items = list(rejections.items())[:top_constraints]
        for i, (name, count) in enumerate(items):
            leaf = "└─" if i == len(items) - 1 else "├─"
            add(f"{leaf} {name:<32} {count:>6,}")

    return "\n".join(lines)


def render_ablations(pairs, refusals) -> str:
    lines: list[str] = []
    add = lines.append

    add(f"measurable ablations ({len(pairs)})")
    if not pairs:
        add("└─ (none)")
    for i, pair in enumerate(pairs):
        leaf = "└─" if i == len(pairs) - 1 else "├─"
        add(f"{leaf} {pair.stage.value}: {pair.component} vs off")

    add("")
    add(f"refused ({len(refusals)})")
    if not refusals:
        add("└─ (none)")
    for i, refusal in enumerate(refusals):
        leaf = "└─" if i == len(refusals) - 1 else "├─"
        add(f"{leaf} {refusal.stage.value}")
        pad = "   " if i == len(refusals) - 1 else "│  "
        for chunk in _wrap(refusal.reason, 66):
            add(f"{pad}   {chunk}")

    return "\n".join(lines)


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    out: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > width and current:
            out.append(current)
            current = word
        else:
            current = candidate
    if current:
        out.append(current)
    return out
