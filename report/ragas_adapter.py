from __future__ import annotations

from dataclasses import dataclass

from report.metrics_registry import get as get_metric


@dataclass(frozen=True)
class RagasScores:

    context_precision: float
    context_recall: float
    n_queries: int
    source: str

    def render(self) -> str:
        return (
            f"context_precision {self.context_precision:.3f} · "
            f"context_recall {self.context_recall:.3f} "
            f"(n={self.n_queries}, {self.source})"
        )

    def as_report_rows(self) -> list[tuple[str, float, str]]:
        rows = []
        for name, value in (
            ("ragas_context_precision", self.context_precision),
            ("ragas_context_recall", self.context_recall),
        ):
            rows.append((name, value, get_metric(name).reason))
        return rows


def _average_precision(retrieved: list[str], gold: set[str]) -> float:
    """AP = (1 / min(|G|, |R|)) · Σ_{i : R_i ∈ G} Precision@i,   i 1-indexed.
    0.0 if G or R is empty, or there are no hits.
    """
    if not gold or not retrieved:
        return 0.0
    hits = 0
    total = 0.0
    for i, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in gold:
            hits += 1
            total += hits / i
    return total / min(len(gold), len(retrieved)) if hits else 0.0


def compute_from_gold(
    runs: list[tuple[list[str], set[str]]],
) -> RagasScores:
    if not runs:
        raise ValueError("no runs to score")

    precisions, recalls = [], []
    for retrieved, gold in runs:
        precisions.append(_average_precision(retrieved, gold))
        recalls.append(
            len(set(retrieved) & gold) / len(gold) if gold else 0.0
        )

    n = len(runs)
    return RagasScores(
        context_precision=sum(precisions) / n,
        context_recall=sum(recalls) / n,
        n_queries=n,
        source="gold spans (exact, no LLM judge)",
    )


def ragas_available() -> bool:
    try:
        import ragas  # noqa: F401
    except ImportError:
        return False
    return True


def compute_with_ragas(
    questions: list[str],
    retrieved_texts: list[list[str]],
    ground_truths: list[str],
) -> RagasScores:
    if not ragas_available():
        raise RuntimeError(
            "the `ragas` extra is not installed — run "
            "`pip install -e '.[ragas]'`. For retrieval metrics from gold "
            "labels, use compute_from_gold(), which is exact and needs no "
            "LLM judge."
        )

    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import context_precision, context_recall

    dataset = Dataset.from_dict(
        {
            "question": questions,
            "contexts": retrieved_texts,
            "ground_truth": ground_truths,
        }
    )
    result = evaluate(dataset, metrics=[context_precision, context_recall])
    return RagasScores(
        context_precision=float(result["context_precision"]),
        context_recall=float(result["context_recall"]),
        n_queries=len(questions),
        source="ragas library (LLM judge)",
    )


def compare(
    gold_scores: RagasScores, ragas_scores: RagasScores
) -> dict[str, float | str]:
    return {
        "context_precision_gold": gold_scores.context_precision,
        "context_precision_ragas": ragas_scores.context_precision,
        "context_precision_gap": abs(
            gold_scores.context_precision - ragas_scores.context_precision
        ),
        "context_recall_gold": gold_scores.context_recall,
        "context_recall_ragas": ragas_scores.context_recall,
        "context_recall_gap": abs(
            gold_scores.context_recall - ragas_scores.context_recall
        ),
        "note": "a large gap is evidence about the LLM judge, not a reason to "
        "prefer either number; neither may select a configuration",
    }
