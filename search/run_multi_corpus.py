from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from chunking.fixed_size import FixedSizeChunker
from config.env import load_env
from pipeline.factory import PipelineFactory
from pipeline.stages import PipelineConfig
from report import card
from report.outcomes import write_outcomes
from report.ragas_adapter import compute_from_gold
from search import space as space_mod
from search.agent import ConfigurationSearch, CorpusProfile
from search.evaluators import document_evaluator
from search.proposer import propose
from search.run_config_search import _next_run_dir

K = 5


@dataclass
class CorpusRun:

    name: str
    profile: CorpusProfile
    outcome: object
    ragas: object
    seconds: float
    decisive: dict[str, tuple[float, str]] = field(default_factory=dict)

    @property
    def chosen(self) -> PipelineConfig | None:
        o = self.outcome
        return o.winner or o.cheapest_equal or o.winning_pipeline


CORPORA: dict[str, tuple[str, str]] = {
    "financial-filings": ("t2", "FinQA"),
    "financial-forum": ("beir", "fiqa"),
    "scientific": ("beir", "scifact"),
    "medical": ("beir", "nfcorpus"),
    "news-multihop": ("multihop", ""),
}


def _load_multihop(limit: int, max_queries: int):
    from benchmarks.multihop_rag import MultiHopRAGBenchmark

    documents, queries = MultiHopRAGBenchmark().load(limit=limit)
    labelled = []
    for q in queries[:max_queries]:
        present = frozenset(d for d in q.relevant_ids if d in documents)
        if present:
            labelled.append((q.question, present))
    return documents, labelled


def _load_beir(name: str, limit: int, max_queries: int):
    from benchmarks.beir_hub import load

    return load(name, limit_documents=limit, max_queries=max_queries)


def _load(key: str, limit: int, max_queries: int):
    kind, arg = CORPORA[key]
    if kind == "t2":
        return _load_t2(arg, limit * 2, max_queries)
    if kind == "beir":
        return _load_beir(arg, limit, max_queries)
    return _load_multihop(limit, max_queries)


def _load_t2(config: str, limit: int, max_queries: int):
    from benchmarks.t2_ragbench import T2RAGBenchBenchmark

    documents, queries = T2RAGBenchBenchmark(config=config).load(limit=limit)
    seen: dict[str, frozenset[str]] = {}
    for q in queries:
        if q.question not in seen:
            seen[q.question] = frozenset(q.relevant_ids)
        if len(seen) >= max_queries:
            break
    return documents, list(seen.items())


def _ranked_documents(factory: PipelineFactory, labelled, config: PipelineConfig, limit: int = 400):
    pipe = factory.pipeline(config)
    runs = []
    for question, gold_docs in labelled[:limit]:
        seen, ordered = set(), []
        for r in pipe.run(question, K):
            doc = r.chunk_id.rsplit("::", 1)[0]
            if doc not in seen:
                seen.add(doc)
                ordered.append(doc)
        runs.append((ordered, set(gold_docs)))
    return runs


def run_corpus(
    name: str, documents, labelled, max_evaluations: int, out_dir: Path
) -> CorpusRun:
    print(f"\n{'=' * 74}\n{name}: {len(documents):,} documents, "
          f"{len(labelled):,} labelled queries\n{'=' * 74}", flush=True)

    chunker = FixedSizeChunker()
    per_doc = {d: len(chunker.chunk(t)) for d, t in documents.items()}
    gold_docs = [d for _q, ids in labelled for d in ids if d in per_doc]

    profile = CorpusProfile(
        name=name,
        n_documents=len(documents),
        n_chunks=sum(per_doc.values()),
        doc_chunk_counts=tuple(per_doc[d] for d in gold_docs),
        n_labels=len(labelled),
        label_granularity="document",
    )
    ctx = space_mod.default_context(k=K, corpus_chunks=profile.n_chunks)

    proposal = propose(profile, ctx, max_query_evaluations=max_evaluations)
    print(proposal.render()[: proposal.render().find("excluded")], flush=True)

    factory = PipelineFactory(documents, log=lambda m: print("  " + m, flush=True))
    evaluate, stats = document_evaluator(factory, labelled, K)

    t0 = time.perf_counter()
    outcome = ConfigurationSearch(
        profile, ctx, stages=proposal.stages, depths=proposal.depths
    ).run(evaluate, paired=False)
    seconds = time.perf_counter() - t0

    decisive = {}
    if outcome.screen:
        for e in outcome.screen.decisive():
            decisive[e.component] = (e.delta, e.verdict)

    chosen = outcome.winner or outcome.cheapest_equal or outcome.winning_pipeline
    ragas = compute_from_gold(_ranked_documents(factory, labelled, chosen)) if chosen else None

    corpus_dir = out_dir / name
    card.write(
        outcome,
        corpus_dir / "REPORT.md",
        corpus_note=(
            f"{name}: {len(documents):,} documents, {len(labelled):,} labelled "
            f"queries (benchmark labels, document-level gold; a hit is any retrieved "
            f"chunk from a gold document). Part of a multi-corpus run."
        ),
        reproduction=("pip install -e .", "python -m search.run_multi_corpus"),
    )
    write_outcomes(
        outcome,
        corpus_dir,
        questions=[q for q, _ in labelled],
        meta={
            "corpus": name,
            "k": K,
            "documents": profile.n_documents,
            "chunks_default_chunker": profile.n_chunks,
            "labels": len(labelled),
            "label_granularity": "document",
            "proposed_stages": {s.value: v for s, v in proposal.stages.items()},
            "proposed_depths": list(proposal.depths),
            "excluded": proposal.excluded,
        },
    )

    print(f"\n  {outcome.summary()[:120]}")
    print(f"  spent {stats['query_evaluations']:,} evaluations in {seconds:.0f}s")
    if ragas:
        print(f"  RAGAS  {ragas.render()}")
    return CorpusRun(name, profile, outcome, ragas, seconds, decisive)


def main() -> None:
    parser = argparse.ArgumentParser(description="E2E across several corpora.")
    parser.add_argument("--limit", type=int, default=2500)
    parser.add_argument("--max-queries", type=int, default=600)
    parser.add_argument("--max-evaluations", type=int, default=60_000)
    parser.add_argument("--splits", nargs="+", default=list(CORPORA))
    args = parser.parse_args()

    load_env()
    out = _next_run_dir(Path("results"), f"{date.today().isoformat()}_multi_corpus")
    out.mkdir(parents=True, exist_ok=False)
    runs: list[CorpusRun] = []
    for key in args.splits:
        try:
            documents, labelled = _load(key, args.limit, args.max_queries)
        except Exception as exc:  # noqa: BLE001 - one corpus must not kill the run
            print(f"\n!! {key}: could not load — {type(exc).__name__}: "
                  f"{str(exc)[:140]}", flush=True)
            continue
        runs.append(run_corpus(key, documents, labelled, args.max_evaluations, out))

    print(f"\n\n{'=' * 74}\nCROSS-CORPUS COMPARISON\n{'=' * 74}\n")
    print(f"{'corpus':<16}{'docs':>7}{'labels':>8}{'chosen configuration':<42}")
    for r in runs:
        chosen = r.chosen
        print(
            f"{r.name:<16}{r.profile.n_documents:>7,}{r.profile.n_labels:>8,}"
            f"  {chosen.label if chosen else '(none)':<40}"
        )

    print(f"\n{'corpus':<16}{'ctx precision':>15}{'ctx recall':>13}")
    for r in runs:
        if r.ragas:
            print(f"{r.name:<16}{r.ragas.context_precision:>15.3f}"
                  f"{r.ragas.context_recall:>13.3f}")

    print("\ndecisive component effects per corpus:")
    every = sorted({c for r in runs for c in r.decisive})
    for component in every:
        cells = []
        for r in runs:
            if component in r.decisive:
                delta, verdict = r.decisive[component]
                cells.append(f"{r.name}: {delta:+.3f} {verdict}")
            else:
                cells.append(f"{r.name}: —")
        print(f"  {component:<18}" + " | ".join(cells))

    signatures = {
        r.chosen.component_signature() for r in runs if r.chosen is not None
    }
    print(f"\ndistinct chosen pipelines across {len(runs)} corpora: {len(signatures)}")
    if len(signatures) == 1:
        print(
            "  -> every corpus chose the SAME pipeline. On this component set a\n"
            "     corpus-conditional search is not earning its cost, and that is\n"
            "     the honest finding rather than something to bury."
        )
    else:
        print(
            "  -> corpora DISAGREE. A per-corpus search finds something a single\n"
            "     hardcoded configuration would miss."
        )

    (out / "summary.json").write_text(
        json.dumps(
            {
                r.name: {
                    "documents": r.profile.n_documents,
                    "labels": r.profile.n_labels,
                    "chunks": r.profile.n_chunks,
                    "chosen": r.chosen.label if r.chosen else None,
                    "verdict": r.outcome.summary()[:200],
                    "decisive": {k: [v[0], v[1]] for k, v in r.decisive.items()},
                    "survivors": [
                        p.metadata.get("label", p.name) for p in r.outcome.survivors
                    ],
                    "hybrid_in_tied_set": any(
                        p.metadata["config"].retrieve == "hybrid"
                        for p in r.outcome.survivors
                        if "config" in p.metadata
                    ),
                    "retrievers_tested": sorted(
                        {c.retrieve for c in r.outcome.outcomes}
                    ),
                    "ragas_context_precision": r.ragas.context_precision if r.ragas else None,
                    "ragas_context_recall": r.ragas.context_recall if r.ragas else None,
                    "seconds": round(r.seconds),
                }
                for r in runs
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
