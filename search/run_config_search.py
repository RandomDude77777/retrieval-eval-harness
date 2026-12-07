from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

from config.env import describe_keys, load_env
from corpora.ugly.cuad.loader import load_cuad_documents
from pipeline.factory import PipelineFactory
from pipeline.stages import NONE, Stage
from report import card
from report.outcomes import write_outcomes
from search import space as space_mod
from search.agent import DEFAULT_FIRST_RUNG, ConfigurationSearch
from search.evaluators import span_evaluator
from search.profiler import profile_corpus
from viz import skeleton

K = 5
QUESTIONS = Path("corpora/ugly/cuad/questions.jsonl")

SWEEP: dict[Stage, list[str]] = {
    Stage.CHUNK: [
        "fixed_200_20",
        "fixed_300_75",
        "fixed_500_100",
        "recursive_300",
        "snap_300",
        "structure_aware",
    ],
    Stage.INDEX_AUGMENT: [NONE],
    Stage.QUERY_TRANSFORM: [NONE],
    Stage.RETRIEVE: ["dense", "lexical", "hybrid"],
    Stage.RERANK: [NONE, "cross_encoder"],
    Stage.VERIFY: [NONE],
}
DEPTHS = (5, 50)


def load_labels() -> list[dict]:
    return [
        json.loads(line)
        for line in QUESTIONS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _next_run_dir(root: Path, base: str) -> Path:
    candidate = root / base
    suffix = 2
    while candidate.exists():
        candidate = root / f"{base}_{suffix}"
        suffix += 1
    return candidate


def _parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="Run a RAG configuration search on CUAD.")
    parser.add_argument("--chunkers", nargs="+", default=SWEEP[Stage.CHUNK])
    parser.add_argument("--retrievers", nargs="+", default=SWEEP[Stage.RETRIEVE])
    parser.add_argument(
        "--query-transforms", nargs="+", default=SWEEP[Stage.QUERY_TRANSFORM],
        help=f"e.g. {NONE} hyde. LLM components need ANTHROPIC_API_KEY or they "
             f"are pruned by C_LLM_AVAILABLE.",
    )
    parser.add_argument("--rerankers", nargs="+", default=SWEEP[Stage.RERANK])
    parser.add_argument("--depths", nargs="+", type=int, default=list(DEPTHS))
    parser.add_argument("--tag", default="config_search", help="results/ folder suffix")
    parser.add_argument(
        "--propose", action="store_true",
        help="let the tool choose the sweep from the corpus profile and the "
             "registry, instead of the --chunkers/--retrievers flags",
    )
    parser.add_argument(
        "--llm-budget", type=int, default=0,
        help="with --propose: LLM calls allowed, enabling HyDE/CRAG/RankGPT/RAPTOR",
    )
    parser.add_argument(
        "--max-evaluations", type=int, default=40_000,
        help="with --propose: ceiling on query-evaluations",
    )
    parser.add_argument(
        "--paired", action="store_true",
        help="use the controlled ablation-pair estimator instead of pooled",
    )
    parser.add_argument(
        "--brute-force", action="store_true",
        help="evaluate every config on every label (no successive elimination), so "
             "the saved outcome matrix is complete",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    applied = load_env()
    print(f"env: loaded {len(applied)} key(s) from .env")
    print(describe_keys())
    print()

    print("loading CUAD...")
    documents = load_cuad_documents()

    from chunking.fixed_size import FixedSizeChunker

    default_chunker = FixedSizeChunker()
    labels = load_labels()
    profile = profile_corpus(
        name="cuad",
        documents=documents,
        chunker=default_chunker,
        labelled_doc_ids=[q["source_doc_id"] for q in labels],
        n_labels=len(labels),
    )
    print(f"{profile.n_documents} docs -> {profile.n_chunks:,} chunks, "
          f"{profile.n_labels} labels")
    print()

    ctx = space_mod.default_context(k=K, corpus_chunks=profile.n_chunks)
    print(f"llm_available = {ctx.llm_available}")

    if args.propose:
        from search.proposer import propose

        proposal = propose(
            profile, ctx, max_llm_calls=args.llm_budget,
            max_query_evaluations=args.max_evaluations,
        )
        print()
        print(proposal.render())
        sweep = proposal.stages
        args.depths = list(proposal.depths)
    else:
        sweep = {
            Stage.CHUNK: args.chunkers,
            Stage.INDEX_AUGMENT: [NONE],
            Stage.QUERY_TRANSFORM: args.query_transforms,
            Stage.RETRIEVE: args.retrievers,
            Stage.RERANK: args.rerankers,
            Stage.VERIFY: [NONE],
        }
    for stage, names in sweep.items():
        if len(names) > 1 or names != [NONE]:
            print(f"  sweep {stage.value:<16} {names}")
    print(f"  sweep depths           {args.depths}")

    factory = PipelineFactory(documents)
    evaluate, stats = span_evaluator(factory, labels, K)
    search = ConfigurationSearch(
        profile, ctx, stages=sweep, depths=tuple(args.depths),
        first_rung=len(labels) if args.brute_force else DEFAULT_FIRST_RUNG,
    )

    print("\nrunning search...")
    t0 = time.perf_counter()
    outcome = search.run(evaluate, paired=args.paired)
    elapsed = time.perf_counter() - t0

    print()
    print(skeleton.render_space(outcome.space))
    print()
    print("=" * 74)
    print(outcome.summary())
    print("=" * 74)
    print()
    print(outcome.log.render())
    print()
    print(f"{stats['evaluations']} config evaluations, "
          f"{factory.stats['chunkings']} chunkings, "
          f"{factory.stats['retriever_builds']} retriever builds, {elapsed:.1f}s")

    run_dir = _next_run_dir(Path("results"), f"{date.today().isoformat()}_cuad_{args.tag}")
    command = f"python -m search.run_config_search {' '.join(sys.argv[1:])}".strip()
    card.write(
        outcome,
        run_dir / "REPORT.md",
        corpus_note=(
            f"Run {date.today().isoformat()} via `{command}`. "
            f"{factory.stats['chunkings']} chunkings and "
            f"{factory.stats['retriever_builds']} retriever builds served "
            f"{stats['evaluations']} configuration evaluations in {elapsed:.0f}s"
            + (f"; hybrid reused an existing dense+lexical index "
               f"{factory.stats['hybrid_reused_index']} time(s)."
               if factory.stats["hybrid_reused_index"] else ".")
            + " Labels: corpora/ugly/cuad/questions.jsonl — 13 with human-supplied "
            "answers, 23 drafted by the model and verified by the human "
            "(corpora/ugly/cuad/LABELING.md)."
        ),
        reproduction=(
            "pip install -e .",
            "python -m corpora.ugly.cuad.fetch_cuad",
            command,
        ),
    )
    write_outcomes(
        outcome,
        run_dir,
        questions=[q["question"] for q in labels],
        meta={
            "corpus": "cuad",
            "k": K,
            "documents": profile.n_documents,
            "chunks_default_chunker": profile.n_chunks,
            "labels": len(labels),
            "label_granularity": "span",
            "command": command,
            "seconds": round(elapsed),
        },
    )
    print(f"\nwrote {run_dir / 'REPORT.md'} and outcomes.csv")


if __name__ == "__main__":
    main()
