from __future__ import annotations

from collections.abc import Callable

from pipeline.factory import PipelineFactory
from pipeline.stages import PipelineConfig

Log = Callable[[str], None]


def span_evaluator(
    factory: PipelineFactory,
    labels: list[dict],
    k: int,
    log: Log = print,
):
    from corpora.ugly.cuad.loader import resolve_gold_span_to_chunk_ids

    resolved: dict[str, list[set[str]]] = {}
    stats = {"evaluations": 0, "query_evaluations": 0}

    def gold_for(chunk: str) -> list[set[str]]:
        if chunk not in resolved:
            _corpus, chunk_index = factory.chunked(chunk)
            golds: list[set[str]] = []
            unresolved = 0
            for label in labels:
                start, end = label["gold_span"]
                ids = set(
                    resolve_gold_span_to_chunk_ids(
                        chunk_index, label["source_doc_id"], start, end
                    )
                )
                unresolved += not ids
                golds.append(ids)
            if unresolved:
                log(
                    f"  ! {unresolved} label(s) have no covering chunk under {chunk}; "
                    f"they are kept and score as misses so query indices stay aligned"
                )
            resolved[chunk] = golds
        return resolved[chunk]

    def evaluate(config: PipelineConfig, indices) -> list[bool]:
        golds = gold_for(config.chunk)
        pipeline = factory.pipeline(config)
        out: list[bool] = []
        for i in indices:
            top = {r.chunk_id for r in pipeline.run(labels[i]["question"], k)}
            out.append(bool(golds[i] & top))
        stats["evaluations"] += 1
        stats["query_evaluations"] += len(indices)
        return out

    return evaluate, stats


def document_evaluator(
    factory: PipelineFactory,
    labelled: list[tuple[str, frozenset[str]]],
    k: int,
    log: Log | None = None,
):
    stats = {"evaluations": 0, "query_evaluations": 0}

    def evaluate(config: PipelineConfig, indices) -> list[bool]:
        pipeline = factory.pipeline(config)
        out: list[bool] = []
        for i in indices:
            question, gold_docs = labelled[i]
            docs = {r.chunk_id.rsplit("::", 1)[0] for r in pipeline.run(question, k)}
            out.append(bool(docs & gold_docs))
        stats["evaluations"] += 1
        stats["query_evaluations"] += len(indices)
        if log is not None:
            log(f"  [eval] {config.label}: {sum(out)}/{len(out)}")
        return out

    return evaluate, stats
