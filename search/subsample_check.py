from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from unittest import mock

from optimizer.beta_selection import prob_better
from pipeline.stages import NONE, PipelineConfig, Stage
from report.outcomes import read_outcomes
from search import agent as agent_mod
from search import space as space_mod
from search.agent import ConfigurationSearch, CorpusProfile, SearchOutcome
from search.screen import ComponentEffect, ScreenReport, _balance, _pool, pooled_effects

DEFAULT_SIZES = (36, 150)
DEFAULT_SUBSETS = 500
DEFAULT_SEED = 20261011
CONFIDENCE = 0.95
MIN_REAL_EFFECT = 0.005
MAX_WRONG_RATE = 0.05
MAX_MEAN_REGRET = 0.02

Matrix = dict[PipelineConfig, list[bool]]


def load_matrix(run_dir: Path) -> tuple[Matrix, dict]:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    n = meta["labels"]
    matrix: Matrix = {}
    for config, by_query in read_outcomes(run_dir / "outcomes.csv").items():
        if len(by_query) != n or set(by_query) != set(range(n)):
            raise ValueError(
                f"{config.label} has {len(by_query)} of {n} questions; this needs a "
                f"complete matrix — rerun with --brute-force"
            )
        matrix[config] = [by_query[q] for q in range(n)]
    return matrix, meta


def sweep_of(configs: list[PipelineConfig]) -> tuple[dict[Stage, list[str]], tuple[int, ...]]:
    stages = {stage: sorted({c.component_at(stage) for c in configs}) for stage in Stage}
    depths = tuple(sorted({c.candidate_depth for c in configs}))
    return stages, depths


def default_deployment() -> PipelineConfig:
    from app import DEFAULT_CONFIG

    return PipelineConfig(**DEFAULT_CONFIG)


def legacy_pooled_effects(outcomes: dict, confidence: float = CONFIDENCE) -> ScreenReport:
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
            with_post = _pool(outcomes, with_configs, f"with:{name}")
            without_post = _pool(outcomes, without_configs, f"without:{name}")
            if with_post.n == 0 or without_post.n == 0:
                continue
            report.effects.append(
                ComponentEffect(
                    stage=stage,
                    component=name,
                    estimator="pooled-legacy",
                    with_post=with_post,
                    without_post=without_post,
                    p_helps=prob_better(with_post, without_post),
                    confidence=confidence,
                    balance=_balance(with_configs, without_configs, stage),
                )
            )
    return report


ESTIMATORS = {"new": pooled_effects, "old": legacy_pooled_effects}


@dataclass
class SubsetResult:
    size: int
    estimator: str
    decisive: list[tuple[str, str, str]]
    deployed: PipelineConfig
    deployed_by: str
    summary: str


def deployed_config(outcome: SearchOutcome, fallback: PipelineConfig) -> tuple[PipelineConfig, str]:
    if outcome.winner is not None:
        return outcome.winner, "winner"
    if outcome.cheapest_equal is not None:
        return outcome.cheapest_equal, "cheapest_equal"
    if outcome.winning_pipeline is not None:
        return outcome.winning_pipeline, "pipeline"
    return fallback, "default"


def run_search(
    matrix: Matrix,
    questions: list[int],
    meta: dict,
    estimator: str = "new",
) -> SearchOutcome:
    stages, depths = sweep_of(list(matrix))
    profile = CorpusProfile(
        name=meta.get("corpus", "?"),
        n_documents=meta.get("documents", 0),
        n_chunks=meta.get("chunks_default_chunker", 0),
        n_labels=len(questions),
        label_granularity=meta.get("label_granularity", "span"),
    )
    ctx = space_mod.default_context(
        k=meta.get("k", 5), corpus_chunks=profile.n_chunks or None, llm_available=False
    )

    def evaluate(config: PipelineConfig, indices) -> list[bool]:
        hits = matrix[config]
        return [hits[questions[i]] for i in indices]

    search = ConfigurationSearch(profile, ctx, confidence=CONFIDENCE, stages=stages, depths=depths)
    with mock.patch.object(agent_mod, "pooled_effects", ESTIMATORS[estimator]):
        return search.run(evaluate, paired=False)


def check_space(matrix: Matrix, meta: dict) -> None:
    stages, depths = sweep_of(list(matrix))
    ctx = space_mod.default_context(
        k=meta.get("k", 5), corpus_chunks=meta.get("chunks_default_chunker") or None,
        llm_available=False,
    )
    valid = set(space_mod.enumerate_space(ctx, depths=depths, stages=stages).valid)
    if valid != set(matrix):
        missing = sorted(c.label for c in valid - set(matrix))
        extra = sorted(c.label for c in set(matrix) - valid)
        raise ValueError(f"space/matrix mismatch: not in matrix {missing}; not in space {extra}")


def run_subset(
    matrix: Matrix, questions: list[int], meta: dict, estimator: str, fallback: PipelineConfig
) -> SubsetResult:
    outcome = run_search(matrix, questions, meta, estimator)
    decisive = [
        (e.stage.value, e.component, e.verdict)
        for e in (outcome.screen.decisive() if outcome.screen else [])
    ]
    config, how = deployed_config(outcome, fallback)
    return SubsetResult(
        size=len(questions),
        estimator=estimator,
        decisive=decisive,
        deployed=config,
        deployed_by=how,
        summary=outcome.summary(),
    )


def full_data_effects(matrix: Matrix) -> dict[tuple[str, str], float]:
    return {(e.stage.value, e.component): e.delta for e in pooled_effects(matrix).effects}


def is_wrong(verdict: str, truth: float) -> bool:
    if abs(truth) < MIN_REAL_EFFECT:
        return True
    return (verdict == "HELPS") != (truth > 0)


def recall(matrix: Matrix) -> dict[PipelineConfig, float]:
    return {c: sum(h) / len(h) for c, h in matrix.items()}


@dataclass
class Tally:

    runs: int = 0
    decisive: int = 0
    wrong: int = 0
    per_component: dict = field(default_factory=dict)
    regrets: list[float] = field(default_factory=list)
    picked_regrets: list[float] = field(default_factory=list)
    deployed: Counter = field(default_factory=Counter)
    deployed_by: Counter = field(default_factory=Counter)

    @property
    def wrong_rate(self) -> float | None:
        return self.wrong / self.decisive if self.decisive else None

    def add(self, result: SubsetResult, truth: dict, recalls: dict, best: float) -> None:
        self.runs += 1
        for stage, component, verdict in result.decisive:
            cell = self.per_component.setdefault(
                f"{stage}:{component}", {"HELPS": 0, "HURTS": 0, "wrong": 0}
            )
            cell[verdict] += 1
            self.decisive += 1
            if is_wrong(verdict, truth[(stage, component)]):
                self.wrong += 1
                cell["wrong"] += 1
        regret = best - recalls[result.deployed]
        self.regrets.append(regret)
        if result.deployed_by != "default":
            self.picked_regrets.append(regret)
        self.deployed[result.deployed.label] += 1
        self.deployed_by[result.deployed_by] += 1

    def as_dict(self) -> dict:
        def stats(xs: list[float]) -> dict | None:
            if not xs:
                return None
            ordered = sorted(xs)
            return {
                "mean": statistics.fmean(xs),
                "median": statistics.median(xs),
                "p90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
                "max": ordered[-1],
                "share_over_2pts": sum(x > MAX_MEAN_REGRET for x in xs) / len(xs),
            }

        return {
            "runs": self.runs,
            "decisive_verdicts": self.decisive,
            "wrong_verdicts": self.wrong,
            "wrong_rate": self.wrong_rate,
            "per_component": self.per_component,
            "regret": stats(self.regrets),
            "regret_when_a_config_was_picked": stats(self.picked_regrets),
            "deployed": dict(self.deployed.most_common()),
            "deployed_by": dict(self.deployed_by),
        }


def check(
    matrix: Matrix,
    meta: dict,
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    subsets: int = DEFAULT_SUBSETS,
    seed: int = DEFAULT_SEED,
    fallback: PipelineConfig | None = None,
    log=print,
) -> dict:
    check_space(matrix, meta)
    fallback = fallback or default_deployment()
    if fallback not in matrix:
        raise ValueError(f"app default {fallback.label} is not in the matrix; cannot score it")

    n = len(next(iter(matrix.values())))
    truth = full_data_effects(matrix)
    recalls = recall(matrix)
    best_config = max(recalls, key=lambda c: (recalls[c], c.fingerprint()))
    best = recalls[best_config]

    rng = random.Random(seed)
    tallies: dict[str, dict[int, Tally]] = {e: {s: Tally() for s in sizes} for e in ESTIMATORS}
    for size in sizes:
        for i in range(subsets):
            questions = rng.sample(range(n), size)
            for estimator in ESTIMATORS:
                result = run_subset(matrix, questions, meta, estimator, fallback)
                tallies[estimator][size].add(result, truth, recalls, best)
            if (i + 1) % 50 == 0:
                log(f"  n={size}: {i + 1}/{subsets} subsets")

    full_outcome = run_search(matrix, list(range(n)), meta, "new")
    full_deployed, full_how = deployed_config(full_outcome, fallback)

    bm25 = PipelineConfig(chunk="fixed_300_75", retrieve="lexical", candidate_depth=50)
    primary = sizes[0]
    new_primary = tallies["new"][primary]
    old_primary = tallies["old"][primary]
    mean_regret = statistics.fmean(new_primary.regrets)
    wrong_rate = new_primary.wrong_rate

    return {
        "corpus": meta.get("corpus"),
        "questions": n,
        "configs": len(matrix),
        "subsets_per_size": subsets,
        "sizes": list(sizes),
        "seed": seed,
        "confidence": CONFIDENCE,
        "min_real_effect": MIN_REAL_EFFECT,
        "full_data": {
            "best": {"config": best_config.label, "recall": best},
            "recall": {c.label: r for c, r in sorted(recalls.items(), key=lambda kv: -kv[1])},
            "effects": {f"{s}:{c}": d for (s, c), d in sorted(truth.items())},
            "tool_on_all_questions": {
                "summary": full_outcome.summary(),
                "deployed": full_deployed.label,
                "deployed_by": full_how,
                "regret": best - recalls[full_deployed],
            },
        },
        "baselines_regret": {
            "bm25 " + bm25.label: best - recalls[bm25] if bm25 in recalls else None,
            "app default " + fallback.label: best - recalls[fallback],
            "uniform random config": statistics.fmean(best - r for r in recalls.values()),
        },
        "results": {
            est: {str(size): tally.as_dict() for size, tally in by_size.items()}
            for est, by_size in tallies.items()
        },
        "pass_criterion": {
            "size": primary,
            "wrong_rate": wrong_rate,
            "max_wrong_rate": MAX_WRONG_RATE,
            "mean_regret": mean_regret,
            "max_mean_regret": MAX_MEAN_REGRET,
            "passes": (wrong_rate is None or wrong_rate <= MAX_WRONG_RATE)
            and mean_regret <= MAX_MEAN_REGRET,
        },
        "prediction": {
            "text": "Old stats overconfident, fix calibrated",
            "old_wrong_rate": old_primary.wrong_rate,
            "new_wrong_rate": wrong_rate,
            "holds": (old_primary.wrong_rate or 0.0) > MAX_WRONG_RATE
            and (wrong_rate is None or wrong_rate <= MAX_WRONG_RATE),
        },
    }


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def _pts(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.2f}"


def render(summary: dict, source: str) -> str:
    lines = [
        f"# Subsample check — {summary['corpus']}",
        "",
        f"*Generated {date.today().isoformat()} from `{source}` by "
        f"`python -m search.subsample_check`. Definitions are pre-registered in "
        f"docs/PREDICTIONS.md, entry \"2026-10-11 — T2 subsample check\".*",
        "",
        f"{summary['configs']} configurations x {summary['questions']:,} questions, "
        f"brute force. {summary['subsets_per_size']} random subsets per size "
        f"(seed {summary['seed']}); on each, the search runs exactly as the tool "
        f"would, once with the current screen (NEW) and once with the 2026-09-07 "
        f"one (OLD).",
        "",
        "## Pre-registered criterion",
        "",
    ]
    pc = summary["pass_criterion"]
    lines += [
        f"At {pc['size']} labels: wrong-sign rate among decisive verdicts "
        f"**{_pct(pc['wrong_rate'])}** (must be ≤ {_pct(pc['max_wrong_rate'])}); "
        f"mean regret of the deployed config **{_pts(pc['mean_regret'])} pts** "
        f"(must be ≤ {_pts(pc['max_mean_regret'])}).",
        "",
        f"**{'PASS' if pc['passes'] else 'FAIL'}**",
        "",
        "## Component verdicts",
        "",
        "A verdict is wrong if the full-data per-question effect has the opposite "
        f"sign or is under {_pts(summary['min_real_effect'])} points.",
        "",
        "| estimator | labels | decisive verdicts | wrong | wrong rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for est in ("old", "new"):
        for size, cell in summary["results"][est].items():
            lines.append(
                f"| {est.upper()} | {size} | {cell['decisive_verdicts']} | "
                f"{cell['wrong_verdicts']} | {_pct(cell['wrong_rate'])} |"
            )
    lines += [
        "",
        "Per component, at each size: HELPS / HURTS calls out of "
        f"{summary['subsets_per_size']} subsets, and how many were wrong.",
        "",
        "| component | full-data effect (pts) | estimator | labels | HELPS | HURTS | wrong |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for key, effect in summary["full_data"]["effects"].items():
        for est in ("old", "new"):
            for size, cell in summary["results"][est].items():
                c = cell["per_component"].get(key, {"HELPS": 0, "HURTS": 0, "wrong": 0})
                lines.append(
                    f"| `{key}` | {100 * effect:+.2f} | {est.upper()} | {size} | "
                    f"{c['HELPS']} | {c['HURTS']} | {c['wrong']} |"
                )
    lines += [
        "",
        "## Deployment",
        "",
        "Regret = best full-data recall minus the deployed config's full-data "
        f"recall, in points. Best: `{summary['full_data']['best']['config']}` at "
        f"{100 * summary['full_data']['best']['recall']:.2f}%.",
        "",
        "| estimator | labels | mean | median | p90 | max | share > 2 pts | "
        "mean when a config was picked | how it was chosen |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for est in ("new", "old"):
        for size, cell in summary["results"][est].items():
            r = cell["regret"]
            picked = cell["regret_when_a_config_was_picked"]
            how = ", ".join(f"{k} {v}" for k, v in cell["deployed_by"].items())
            lines.append(
                f"| {est.upper()} | {size} | {_pts(r['mean'])} | {_pts(r['median'])} | "
                f"{_pts(r['p90'])} | {_pts(r['max'])} | {_pct(r['share_over_2pts'])} | "
                f"{_pts(picked['mean'] if picked else None)} | {how} |"
            )
    lines += ["", "Baselines (no labels needed):", ""]
    for name, regret in summary["baselines_regret"].items():
        lines.append(f"- {name}: {_pts(regret)} pts")
    full = summary["full_data"]["tool_on_all_questions"]
    lines += [
        f"- the tool on all {summary['questions']:,} questions: `{full['deployed']}` "
        f"({full['deployed_by']}), {_pts(full['regret'])} pts — {full['summary']}",
        "",
        "Most deployed configs (NEW):",
        "",
    ]
    for size, cell in summary["results"]["new"].items():
        top = list(cell["deployed"].items())[:5]
        lines.append(f"- {size} labels: " + "; ".join(f"`{k}` x{v}" for k, v in top))
    lines += [
        "",
        "## Full-data recall",
        "",
        "| config | recall@k |",
        "|---|---:|",
    ]
    for label, r in summary["full_data"]["recall"].items():
        lines.append(f"| `{label}` | {100 * r:.2f}% |")
    lines += [
        "",
        "## Limits",
        "",
        "- Subsets are drawn from the questions the truth is computed on; at 150 "
        "labels about an eighth of the truth is the subset itself, so the check is "
        "mildly optimistic there.",
        "- One corpus. A pass says the statistics are calibrated on this corpus.",
        "- Stage lists are rebuilt from the matrix in sorted order, which can only "
        "change which of two exactly tied configs is called the leader.",
        "",
    ]
    return "\n".join(lines)


def write(summary: dict, out_dir: Path, source: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "REPORT.md").write_text(render(summary, source), encoding="utf-8")


def main() -> None:
    from search.run_config_search import _next_run_dir

    parser = argparse.ArgumentParser(description="Do the search's verdicts at 36 labels survive contact with 1,198?")
    parser.add_argument("run_dir", type=Path, help="a brute-force run with outcomes.csv")
    parser.add_argument("--sizes", nargs="+", type=int, default=list(DEFAULT_SIZES))
    parser.add_argument("--subsets", type=int, default=DEFAULT_SUBSETS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--tag", default="subsample_check")
    args = parser.parse_args()

    matrix, meta = load_matrix(args.run_dir)
    print(f"{len(matrix)} configs x {meta['labels']:,} questions from {args.run_dir}")
    summary = check(matrix, meta, tuple(args.sizes), args.subsets, args.seed)
    out = _next_run_dir(Path("results"), f"{date.today().isoformat()}_{args.tag}")
    write(summary, out, str(args.run_dir))
    pc = summary["pass_criterion"]
    print(f"\nwrong-sign rate {_pct(pc['wrong_rate'])}, mean regret "
          f"{_pts(pc['mean_regret'])} pts at {pc['size']} labels -> "
          f"{'PASS' if pc['passes'] else 'FAIL'}")
    print(f"wrote {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
