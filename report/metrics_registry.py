from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MetricFamily(str, Enum):
    RETRIEVAL_SET = "retrieval_set"
    RETRIEVAL_RANK = "retrieval_rank"
    GENERATION = "generation"
    COST = "cost"


@dataclass(frozen=True)
class Metric:
    name: str
    family: MetricFamily
    can_decide: bool
    higher_is_better: bool
    reason: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if not self.can_decide and not self.reason:
            raise ValueError(
                f"metric '{self.name}' is marked non-deciding but gives no reason; "
                f"an unexplained prohibition will be ignored by the next person"
            )


METRICS: tuple[Metric, ...] = (
    Metric(
        name="recall_at_k",
        family=MetricFamily.RETRIEVAL_SET,
        can_decide=True,
        higher_is_better=True,
        source="eval/metrics.py — Success@k semantics, TREC/BEIR convention",
    ),
    Metric(
        name="mrr",
        family=MetricFamily.RETRIEVAL_RANK,
        can_decide=True,
        higher_is_better=True,
        source="eval/metrics.py — first-hit reciprocal rank",
    ),
    Metric(
        name="latency_ms",
        family=MetricFamily.COST,
        can_decide=False,
        higher_is_better=False,
        reason=(
            "a tie-breaker, not a selection criterion — choosing on latency would "
            "systematically prefer the cheapest arm regardless of whether it retrieves "
            "anything, and BM25 at 0.33 ms would win every search by default"
        ),
        source="eval/runner.py — per-query wall clock",
    ),
    Metric(
        name="ragas_context_precision",
        family=MetricFamily.RETRIEVAL_RANK,
        can_decide=False,
        higher_is_better=True,
        reason=(
            "context-precision-style metrics do not preserve config ranking: mean "
            "Kendall tau = 0.08 against human-query rankings, and -0.67 on one dataset "
            "(i.e. it ordered configs BACKWARDS). Reportable, never decisive"
        ),
        source="docs/SYNTHETIC_QUERIES.md; arXiv:2508.11758",
    ),
    Metric(
        name="ragas_context_recall",
        family=MetricFamily.RETRIEVAL_SET,
        can_decide=False,
        higher_is_better=True,
        reason=(
            "NOT independently measured — the tau = 0.08 (and -0.67) rank-correlation "
            "finding is for context PRECISION, not recall, and claiming it for recall "
            "would be overclaiming. Blocked on two grounds instead: it is the same "
            "metric family as the one that was measured and inverted, and it requires "
            "an LLM judge, introducing a second model whose own ranking behaviour has "
            "never been measured on this corpus. Reportable; not evidence to decide on"
        ),
        source="docs/SYNTHETIC_QUERIES.md",
    ),
    Metric(
        name="ragas_faithfulness",
        family=MetricFamily.GENERATION,
        can_decide=False,
        higher_is_better=True,
        reason=(
            "a generation metric. This harness measures RETRIEVAL; scoring a generator "
            "would conflate two stages, and docs/SYNTHETIC_QUERIES.md found generator "
            "ranking from synthetic queries goes NEGATIVE (tau -0.30 to -0.35)"
        ),
        source="docs/SYNTHETIC_QUERIES.md; arXiv:2508.11758",
    ),
)

_BY_NAME = {m.name: m for m in METRICS}


def get(name: str) -> Metric:
    try:
        return _BY_NAME[name]
    except KeyError:
        raise KeyError(
            f"unknown metric '{name}'. Register it in report/metrics_registry.py with "
            f"an explicit can_decide judgement before using it — an unregistered metric "
            f"has no evidence behind it either way."
        ) from None


def decidable() -> list[Metric]:
    return [m for m in METRICS if m.can_decide]


def reporting_only() -> list[Metric]:
    return [m for m in METRICS if not m.can_decide]


def assert_decidable(name: str) -> Metric:
    metric = get(name)
    if not metric.can_decide:
        raise ValueError(
            f"'{name}' cannot be used to select a configuration.\n"
            f"  Reason: {metric.reason}\n"
            f"  Source: {metric.source}\n"
            f"  Decidable metrics: {[m.name for m in decidable()]}"
        )
    return metric
