from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

from config.env import describe_keys, load_env
from pipeline.factory import PipelineFactory
from pipeline.stages import NONE, Stage
from report import card
from report.outcomes import write_outcomes
from search import space as space_mod
from search.agent import DEFAULT_FIRST_RUNG, ConfigurationSearch, CorpusProfile
from search.evaluators import document_evaluator
from search.run_config_search import _next_run_dir
from viz import skeleton

K = 5

SWEEP: dict[Stage, list[str]] = {
    Stage.CHUNK: ["fixed_300_75", "fixed_500_100", "snap_300", "recursive_300"],
    Stage.INDEX_AUGMENT: [NONE],
    Stage.QUERY_TRANSFORM: [NONE],
    Stage.RETRIEVE: ["dense", "lexical", "hybrid"],
    Stage.RERANK: [NONE, "cross_encoder"],
    Stage.VERIFY: [NONE],
}
DEPTHS = (50,)


def main() -> None:
    parser = argparse.ArgumentParser(description="Configuration search on T2-RAGBench.")
    parser.add_argument("--config", default="FinQA", help="FinQA | ConvFinQA | TAT-DQA")
    parser.add_argument("--limit", type=int, default=3000, help="rows to load")
    parser.add_argument("--max-queries", type=int, default=1500,
                        help="labels actually evaluated; the binding cost per config")
    parser.add_argument("--tag", default="t2_search")
    parser.add_argument(
        "--brute-force", action="store_true",
        help="evaluate every config on every label, so the saved outcome matrix "
             "is complete (needed by search/subsample_check.py)",
    )
    args = parser.parse_args()

    load_env()
    print(describe_keys())
    print()

    from benchmarks.t2_ragbench import T2RAGBenchBenchmark

    print(f"loading T2-RAGBench {args.config} (limit {args.limit})...", flush=True)
    documents, queries = T2RAGBenchBenchmark(config=args.config).load(limit=args.limit)
    queries = queries[: args.max_queries]

    gold = {q.question: frozenset(q.relevant_ids) for q in queries}
    questions = list(gold)
    print(f"{len(documents):,} documents, {len(questions):,} distinct labelled queries")
    print()

    from chunking.fixed_size import FixedSizeChunker

    default_chunker = FixedSizeChunker()
    chunks_per_doc = {d: len(default_chunker.chunk(t)) for d, t in documents.items()}
    gold_docs = [d for ids in gold.values() for d in ids if d in chunks_per_doc]

    profile = CorpusProfile(
        name=f"t2-ragbench/{args.config}",
        n_documents=len(documents),
        n_chunks=sum(chunks_per_doc.values()),
        doc_chunk_counts=tuple(chunks_per_doc[d] for d in gold_docs),
        phrasing_divergence=None,
        n_labels=len(questions),
        label_granularity="document",
    )
    print(f"{profile.n_documents:,} docs -> {profile.n_chunks:,} chunks, "
          f"{profile.n_labels:,} labels")

    ctx = space_mod.default_context(k=K, corpus_chunks=profile.n_chunks)
    factory = PipelineFactory(documents, log=lambda m: print(m, flush=True))
    labelled = [(q, gold[q]) for q in questions]
    evaluate, stats = document_evaluator(
        factory, labelled, K, log=lambda m: print(m, flush=True)
    )
    search = ConfigurationSearch(
        profile, ctx, stages=SWEEP, depths=DEPTHS,
        first_rung=len(questions) if args.brute_force else DEFAULT_FIRST_RUNG,
    )

    print("\nrunning search...", flush=True)
    t0 = time.perf_counter()
    outcome = search.run(evaluate, paired=False)
    elapsed = time.perf_counter() - t0

    print()
    print(skeleton.render_space(outcome.space))
    print()
    print("=" * 74)
    print(outcome.summary())
    print("=" * 74)
    print(outcome.log.render())
    print(f"\n{stats['evaluations']} evaluations, {factory.stats['chunkings']} chunkings, "
          f"{elapsed:.0f}s")

    run_dir = _next_run_dir(Path("results"), f"{date.today().isoformat()}_{args.tag}")
    command = f"python -m search.run_t2_search {' '.join(sys.argv[1:])}".strip()
    card.write(
        outcome,
        run_dir / "REPORT.md",
        reproduction=("pip install -e .", command),
        corpus_note=(
            f"T2-RAGBench {args.config}, CC-BY-4.0 (arXiv:2506.12071). Labels are the "
            f"benchmark's own, not hand-authored by this project. Run via "
            f"`{command}`. "
            f"Gold is a whole CONTEXT, not a character span, so a hit is any "
            f"retrieved chunk belonging to the gold document — Success@k at the "
            f"granularity this benchmark's ground truth actually has. This measures "
            f"CROSS-DOCUMENT identification over {len(documents):,} documents, where "
            f"CUAD measures within-document localization over 510; the two are not "
            f"averageable. {factory.stats['chunkings']} chunkings served "
            f"{stats['evaluations']} evaluations in {elapsed:.0f}s."
        ),
    )
    write_outcomes(
        outcome,
        run_dir,
        questions=questions,
        meta={
            "corpus": f"t2-ragbench/{args.config}",
            "k": K,
            "documents": profile.n_documents,
            "chunks_default_chunker": profile.n_chunks,
            "labels": len(questions),
            "label_granularity": "document",
            "brute_force": args.brute_force,
            "command": command,
            "seconds": round(elapsed),
        },
    )
    print(f"\nwrote {run_dir / 'REPORT.md'} and outcomes.csv")


if __name__ == "__main__":
    main()
