from __future__ import annotations

from datetime import date

from report import metrics_registry
from search.agent import SearchOutcome
from search.screen import ComponentEffect

_TEMPLATE_VERSION = "1.0"


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _effect_row(effect: ComponentEffect) -> str:
    required = effect.required_n()
    if effect.decisive:
        need = "—"
    elif required is None:
        need = "unreachable"
    else:
        need = f"~{required}"
    balance = (
        f"{effect.balance.worst:.2f}" if effect.balance is not None else "controlled"
    )
    return (
        f"| {effect.stage.value} | `{effect.component}` | {effect.estimator} | "
        f"{effect.delta:+.3f} | {effect.p_helps:.3f} | **{effect.verdict}** | "
        f"{balance} | {need} |"
    )


DEFAULT_REPRODUCTION = (
    "pip install -e .",
    "python -m corpora.ugly.cuad.fetch_cuad",
    "python -m search.run_config_search",
)


def render(
    outcome: SearchOutcome,
    corpus_note: str = "",
    reproduction: tuple[str, ...] | list[str] | None = None,
) -> str:
    p = outcome.profile
    lines: list[str] = []
    add = lines.append

    add(f"# RAG Configuration Report — {p.name}")
    add("")
    add(f"*Template v{_TEMPLATE_VERSION} · generated {date.today().isoformat()}*")
    add("")
    add(f"## Verdict")
    add("")
    add(f"> **{outcome.summary()}**")
    add("")
    if outcome.stratification_required:
        add(f"**Stratification required.** {outcome.stratification_required}")
        add("")
    if outcome.inconclusive_reason:
        add(f"**Why no winner is named.** {outcome.inconclusive_reason}")
        add("")

    add("## 1. Corpus profile")
    add("")
    add("Measured without any ground truth, except the label count.")
    add("")
    add("| property | value |")
    add("|---|---|")
    add(f"| documents | {p.n_documents:,} |")
    add(f"| chunks | {p.n_chunks:,} |")
    add(f"| median chunks per labelled document | {p.median_doc_chunks:.0f} |")
    if p.phrasing_divergence is not None:
        add(
            f"| phrasing divergence (whole-document vocabulary Jaccard) | "
            f"{p.phrasing_divergence:.3f} |"
        )
    add(f"| labelled questions | **{p.n_labels}** |")
    if corpus_note:
        add("")
        add(corpus_note)
    add("")

    space = outcome.space
    add("## 2. Configuration space and validity pruning")
    add("")
    add(
        f"Enumerated **{space.total_enumerated:,}** configurations; "
        f"**{space.n_valid:,}** are legitimate pipelines and "
        f"**{space.n_rejected:,}** were rejected before any evaluation was spent. "
        f"The survivors need **{space.index_builds_required}** index builds, not "
        f"{space.n_valid:,}, because only two stages are index-time."
    )
    add("")
    rejections = space.rejections_by_constraint()
    if rejections:
        add("| constraint | configs rejected | kind |")
        add("|---|---:|---|")
        kinds = {
            "S_": "structural",
            "T_": "threshold",
            "C_": "capability",
        }
        for name, count in rejections.items():
            kind = next((v for k, v in kinds.items() if name.startswith(k)), "?")
            add(f"| `{name}` | {count:,} | {kind} |")
        add("")
        add(
            "Threshold rejections are not conservatism — they remove configurations "
            "whose effect on the decision metric is provably zero. A reranker handed "
            "exactly *k* candidates reorders a set and then returns that same set, so "
            "`recall@k` cannot move."
        )
        add("")

    add("## 3. Component main effects")
    add("")
    if outcome.screen is None or not outcome.screen.effects:
        add("No effects estimated — no configuration survived validity pruning.")
        add("")
    else:
        screen = outcome.screen
        add(
            "`delta` is the mean, over questions, of the per-question difference in "
            "recall@k between configurations with and without the component. "
            "`P(helps)` is the posterior probability that this mean is positive, with "
            "the QUESTION as the unit of evidence (a paired-t posterior; exact McNemar "
            "for single ablation pairs). `balance` is the worst total-variation "
            "distance between the with/without pools across the other stages — 0.00 "
            "is a clean contrast, and `controlled` means the estimate came from "
            "single-stage ablation pairs, which cannot be confounded by construction. "
            "`labels needed` is the number of labelled questions at which an effect "
            "of the observed size would be detected with 80% power."
        )
        add("")
        add("| stage | component | estimator | delta | P(helps) | verdict | balance | labels needed |")
        add("|---|---|---|---:|---:|---|---:|---:|")
        for effect in screen.sorted_effects():
            add(_effect_row(effect))
        add("")

        indistinguishable = screen.indistinguishable()
        if indistinguishable:
            add(
                f"**{len(indistinguishable)} of {len(screen.effects)} components are "
                f"indistinguishable from no-op at this label count.** That is a result "
                f"about the evidence, not about the components: it says this label set "
                f"cannot tell whether they help. The `labels needed` column is what it "
                f"would take, holding the observed effect size and spread fixed."
            )
            add("")
        if screen.constant_stages:
            add(
                "Stages with only one surviving option, for which no contrast is "
                "defined: "
                + ", ".join(f"`{s.value}`" for s in screen.constant_stages)
                + "."
            )
            add("")

    if outcome.interactions:
        add("## 3b. Interactions — where a main effect misleads")
        add("")
        add(
            "A main effect is a component's average across everything else in the "
            "sweep. A component that genuinely helps in one context and hurts in "
            "another averages to nothing and is reported INDISTINGUISHABLE. These "
            "are the pairs where that happens, worst first. `spread` is the size of "
            "what the main effect hid."
        )
        add("")
        add("| component | moderated by | conditional effects | spread | sign flips |")
        add("|---|---|---|---:|---|")
        for e in outcome.interactions[:12]:
            cells = " · ".join(
                f"{lvl}: {e.delta_at(lvl):+.3f}" for lvl in sorted(e.per_level)
            )
            flip = "**yes**" if e.qualitative else "no"
            add(
                f"| `{e.component}` | `{e.moderator.value}` | {cells} | "
                f"{e.spread:.3f} | {flip} |"
            )
        add("")
        flips = [e for e in outcome.interactions if e.qualitative]
        if flips:
            add(
                f"**{len(flips)} interaction(s) flip sign.** For those, the main "
                f"effect in section 3 is not merely imprecise — it is misleading, "
                f"and the component should be chosen per context rather than "
                f"globally."
            )
            add("")

    add("## 4. Surviving configurations")
    add("")
    if not outcome.survivors:
        add("None.")
        add("")
    else:
        add("| configuration | recall (posterior mean) | 95% credible interval | n |")
        add("|---|---:|---|---:|")
        for post in sorted(outcome.survivors, key=lambda p: -p.mean):
            lo, hi = post.credible_interval(0.95)
            label = post.metadata.get("label", post.name)
            add(
                f"| `{label}` | {_fmt_pct(post.mean)} | "
                f"[{_fmt_pct(lo)}, {_fmt_pct(hi)}] | {post.n} |"
            )
        add("")
        if len(outcome.survivors) > 1:
            add(
                f"These {len(outcome.survivors)} configurations are **not** ranked. "
                f"They survived elimination together, which means the evidence does not "
                f"separate them. Presenting the top row as a winner would be reporting "
                f"the loudest draw from a distribution."
            )
            add("")
        add(f"Eliminated: **{len(outcome.eliminated)}** configurations.")
        add("")

    recommendation = outcome.cost_recommendation()
    if recommendation and "note" not in recommendation:
        add("## 4b. Cost, among the statistical equals")
        add("")
        add(
            "Quality decided **eligibility** — only configurations the evidence could "
            "not separate from the leader appear above. Cost decides **among them**. "
            "Cost never promotes a configuration over one that is measurably better; "
            "it only chooses between configurations measurement has already declared "
            "equivalent. When the labels cannot separate quality, this is the only "
            "remaining real signal."
        )
        add("")
        add(f"**Recommended: `{recommendation['chosen']}`**")
        add("")
        add("| dimension | chosen vs most expensive equal |")
        add("|---|---|")
        for key in (
            "llm_calls_per_query",
            "index_weight",
            "query_weight",
            "est_usd_per_1k_queries",
        ):
            add(f"| {key.replace('_', ' ')} | {recommendation[key]} |")
        add("")
        add(f"Most expensive equal: `{recommendation['most_expensive_equal']}`")
        add("")
        add(f"*{recommendation['caveat']}.*")
        add("")

    add("## 5. Metrics — what decided, and what only reported")
    add("")
    add("| metric | family | role |")
    add("|---|---|---|")
    for metric in metrics_registry.decidable():
        add(f"| `{metric.name}` | {metric.family.value} | **decided** |")
    for metric in metrics_registry.reporting_only():
        add(f"| `{metric.name}` | {metric.family.value} | reported only |")
    add("")
    add("Why the reporting-only metrics may not decide:")
    add("")
    for metric in metrics_registry.reporting_only():
        add(f"- **`{metric.name}`** — {metric.reason} *({metric.source})*")
    add("")

    add("## 6. Decision log")
    add("")
    add(
        "Every rule that fired, in order, with the numbers that triggered it. This is "
        "the audit trail: the search is deterministic, so replaying it with the same "
        "seed, labels and corpus reproduces this log exactly."
    )
    add("")
    add("```")
    add(outcome.log.render() or "(empty)")
    add("```")
    add("")

    add("## 7. Reproduction")
    add("")
    add("```bash")
    for command in reproduction or DEFAULT_REPRODUCTION:
        add(command)
    add("```")
    add("")
    add(
        "Per-question outcomes are saved next to this report as `outcomes.csv`, so "
        "every number above can be recomputed without re-running retrieval. Gold "
        "labels are never generated, edited or repaired by any part of this system "
        "(docs/PROTOCOL.md)."
    )
    add("")

    return "\n".join(lines)


def write(
    outcome: SearchOutcome,
    path,
    corpus_note: str = "",
    reproduction: tuple[str, ...] | list[str] | None = None,
) -> None:
    from pathlib import Path

    target = Path(path)
    if target.exists():
        raise FileExistsError(
            f"{target} already exists; every run writes a new dated results/ folder "
            f"(docs/PROTOCOL.md)"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        render(outcome, corpus_note=corpus_note, reproduction=reproduction),
        encoding="utf-8",
    )
