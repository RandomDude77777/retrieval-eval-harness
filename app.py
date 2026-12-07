from __future__ import annotations

import json
import sys
from pathlib import Path

CORPUS_DIR = Path("corpus")
DOCUMENTS_DIR = CORPUS_DIR / "documents"
QUESTIONS_FILE = CORPUS_DIR / "questions.jsonl"
RESULTS_DIR = Path("results")
CHOSEN_CONFIG = CORPUS_DIR / "chosen_config.json"

DEFAULT_CONFIG = {"chunk": "fixed_300_75", "retrieve": "hybrid", "candidate_depth": 50}

W = 74


def rule(char: str = "─") -> str:
    return char * W


def box(title: str, lines: list[str]) -> str:
    out = ["┌" + f" {title} ".center(W - 2, "─") + "┐"]
    for line in lines:
        out.append("│" + line[: W - 2].ljust(W - 2) + "│")
    out.append("└" + "─" * (W - 2) + "┘")
    return "\n".join(out)


def ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"{prompt}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return "q"
    return answer or default


def pause() -> None:
    ask("\npress enter to continue", " ")


def ensure_corpus() -> None:
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    readme = CORPUS_DIR / "README.md"
    if not readme.exists():
        readme.write_text(
            "# Your corpus\n\n"
            "Two things go here.\n\n"
            "## 1. `documents/` — the text to search\n\n"
            "Drop `.txt` or `.md` files in. One file per document. Nested\n"
            "folders are fine. PDFs are not read — convert them first\n"
            "(`pdftotext`), because a silent OCR failure produces an empty\n"
            "document that scores as a miss the retriever did not cause.\n\n"
            "## 2. `questions.jsonl` — what a correct answer looks like\n\n"
            "One JSON object per line:\n\n"
            "```json\n"
            '{"question": "What is the governing law?",\n'
            ' "source_doc_id": "acme_agreement",\n'
            ' "gold_span": [1402, 1478]}\n'
            "```\n\n"
            "`source_doc_id` is the filename without its extension.\n"
            "`gold_span` is the character range in that file containing the\n"
            "answer.\n\n"
            "**Without these the tool cannot optimise anything.** Choosing\n"
            "between configurations means measuring which one finds the right\n"
            "answer more often, and that needs known right answers. The tool\n"
            "will tell you how many you need for the comparison you want; on\n"
            "one real corpus the figure was ~2,600, and 36 was not close.\n",
            encoding="utf-8",
        )
    (CORPUS_DIR / ".gitignore").write_text(
        "documents/\nquestions.jsonl\nchosen_config.json\n", encoding="utf-8"
    )


def load_documents() -> dict[str, str]:
    if not DOCUMENTS_DIR.is_dir():
        return {}
    documents: dict[str, str] = {}
    for path in sorted(DOCUMENTS_DIR.rglob("*")):
        if path.suffix.lower() in (".txt", ".md") and path.is_file():
            documents[path.stem] = path.read_text(encoding="utf-8", errors="replace")
    return documents


def load_questions() -> list[dict]:
    if not QUESTIONS_FILE.is_file():
        return []
    out = []
    for n, line in enumerate(QUESTIONS_FILE.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            print(f"  ! {QUESTIONS_FILE}:{n} is not valid JSON — {exc}")
    return out


def screen_corpus() -> None:
    ensure_corpus()
    documents = load_documents()
    questions = load_questions()

    lines = [
        f"  documents/          {len(documents):,} files",
        f"  questions.jsonl     {len(questions):,} labelled questions",
        "",
    ]
    if documents:
        sizes = sorted(len(t) for t in documents.values())
        lines += [
            f"  size (chars)        min {sizes[0]:,} / median "
            f"{sizes[len(sizes) // 2]:,} / max {sizes[-1]:,}",
            "",
        ]

    print(box("CORPUS", lines))
    print()

    if not documents:
        print(f"  No documents yet. Put .txt or .md files in {DOCUMENTS_DIR}/")
        print(f"  See {CORPUS_DIR / 'README.md'} for the format.")
        pause()
        return

    from search.profiler import describe, profile_corpus
    from chunking.fixed_size import FixedSizeChunker

    labelled = [q.get("source_doc_id") for q in questions]
    profile = profile_corpus(
        name="corpus",
        documents=documents,
        chunker=FixedSizeChunker(),
        labelled_doc_ids=[d for d in labelled if d in documents] or None,
        n_labels=len(questions),
    )
    print(describe(profile, k=5))
    print()

    missing = {d for d in labelled if d and d not in documents}
    if missing:
        print(f"  ! {len(missing)} question(s) point at documents not in the corpus,")
        print(f"    e.g. {sorted(missing)[:3]} — these cannot be scored.")
    if not questions:
        print("  ! No labelled questions. Optimisation is unavailable — see")
        print(f"    {CORPUS_DIR / 'README.md'}. You can still use Query (3).")
    pause()


def screen_optimise() -> None:
    documents = load_documents()
    questions = load_questions()

    if not documents:
        print("\n  No documents. Add some in Corpus (1) first.\n")
        pause()
        return

    if not questions:
        print(
            box(
                "OPTIMISE — UNAVAILABLE",
                [
                    "  No labelled questions in corpus/questions.jsonl.",
                    "",
                    "  Choosing between configurations means measuring which finds",
                    "  the right answer more often. That needs known right answers.",
                    "",
                    "  This tool will not rank configurations without them. A",
                    "  ranking built on no evidence looks exactly like a ranking",
                    "  built on evidence, which is the failure it exists to avoid.",
                    "",
                    f"  Format: {CORPUS_DIR / 'README.md'}",
                ],
            )
        )
        pause()
        return

    from chunking.fixed_size import FixedSizeChunker
    from search import space as space_mod
    from search.profiler import profile_corpus

    print("\n  profiling corpus...", flush=True)
    profile = profile_corpus(
        name="corpus",
        documents=documents,
        chunker=FixedSizeChunker(),
        labelled_doc_ids=[q["source_doc_id"] for q in questions],
        n_labels=len(questions),
    )
    ctx = space_mod.default_context(k=5, corpus_chunks=profile.n_chunks)

    from search.proposer import propose

    llm_budget = 2000 if ctx.llm_available else 0
    proposal = propose(profile, ctx, max_llm_calls=llm_budget)
    sweep = proposal.stages
    space = space_mod.enumerate_space(ctx, depths=proposal.depths, stages=sweep)

    print()
    print(proposal.render())
    print()
    print(
        box(
            "OPTIMISE",
            [
                f"  documents           {profile.n_documents:,}",
                f"  chunks              {profile.n_chunks:,}",
                f"  labelled questions  {profile.n_labels:,}",
                "",
                f"  configurations      {space.total_enumerated} enumerated, "
                f"{space.n_valid} valid",
                f"  index builds        {space.index_builds_required}",
                "",
                "  Configurations are evaluated on a small random sample first;",
                "  the ones the evidence rules out are dropped, and the rest of",
                "  the budget goes to survivors. Typically ~40% of brute force.",
            ],
        )
    )
    print()
    if ask("run the search? (y/n)", "y").lower() not in ("y", "yes"):
        return

    from pipeline.factory import PipelineFactory
    from report import card
    from report.outcomes import write_outcomes
    from search.agent import ConfigurationSearch
    from search.evaluators import span_evaluator
    from search.run_config_search import _next_run_dir
    from datetime import date

    factory = PipelineFactory(documents, log=lambda m: print("  " + m, flush=True))
    evaluate, _stats = span_evaluator(
        factory, questions, 5, log=lambda m: print("  " + m, flush=True)
    )

    print()
    search = ConfigurationSearch(profile, ctx, stages=sweep, depths=proposal.depths)
    outcome = search.run(evaluate, paired=False)

    print()
    print(rule("═"))
    print(outcome.summary())
    print(rule("═"))
    print()
    print(outcome.log.render())

    run_dir = _next_run_dir(RESULTS_DIR, f"{date.today().isoformat()}_corpus")
    card.write(
        outcome,
        run_dir / "REPORT.md",
        corpus_note="Run from the app.",
        reproduction=("pip install -e .", "python app.py   # then Optimise (2)"),
    )
    write_outcomes(
        outcome,
        run_dir,
        questions=[q["question"] for q in questions],
        meta={"corpus": "app", "k": 5, "documents": len(documents), "labels": len(questions)},
    )
    print(f"\n  report: {run_dir / 'REPORT.md'}")

    chosen = outcome.winner or outcome.cheapest_equal or outcome.winning_pipeline
    if chosen is not None:
        CHOSEN_CONFIG.write_text(
            json.dumps(
                {
                    "chunk": chosen.chunk,
                    "index_augment": chosen.index_augment,
                    "query_transform": chosen.query_transform,
                    "retrieve": chosen.retrieve,
                    "rerank": chosen.rerank,
                    "verify": chosen.verify,
                    "candidate_depth": chosen.candidate_depth,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  saved  : {CHOSEN_CONFIG}  ({chosen.label})")
        print("\n  Query (3) will now use this configuration.")
    pause()


def screen_query() -> None:
    documents = load_documents()
    if not documents:
        print("\n  No documents. Add some in Corpus (1) first.\n")
        pause()
        return

    from pipeline.factory import PipelineFactory
    from pipeline.stages import PipelineConfig

    if CHOSEN_CONFIG.is_file():
        saved = json.loads(CHOSEN_CONFIG.read_text(encoding="utf-8"))
        config = PipelineConfig(**saved)
        source = "chosen by the optimiser"
    else:
        config = PipelineConfig(**DEFAULT_CONFIG)
        source = "DEFAULT — nothing has been measured on this corpus"

    print(box("QUERY", [f"  configuration  {config.label}", f"  source         {source}"]))
    print("\n  building index...", flush=True)

    factory = PipelineFactory(documents, log=lambda m: print("  " + m, flush=True))
    pipeline = factory.pipeline(config)
    corpus = pipeline.index.texts
    print(f"  {len(corpus):,} entries indexed. Enter a question, or 'q' to go back.\n")

    while True:
        question = ask("  ?")
        if question.lower() in ("q", "quit", "exit", ""):
            return
        results = pipeline.run(question, 5)
        if not results:
            print("    (nothing retrieved)\n")
            continue
        print()
        for rank, r in enumerate(results, 1):
            doc = r.chunk_id.rsplit("::", 1)[0]
            text = " ".join(corpus[r.chunk_id].split())[:280]
            print(f"  [{rank}] {doc}  (score {r.score:.3f})")
            print(f"      {text}...")
            print()


def screen_report() -> None:
    reports = sorted(RESULTS_DIR.glob("*/REPORT.md"), key=lambda p: p.stat().st_mtime)
    if not reports:
        print("\n  No reports yet. Run Optimise (2).\n")
        pause()
        return
    latest = reports[-1]
    print(f"\n  {latest}\n")
    print(rule())
    text = latest.read_text(encoding="utf-8")
    head, _, _ = text.partition("## 3.")
    print(head.strip()[:3500])
    print(rule())
    print(f"\n  full report: {latest}")
    pause()


def main() -> None:
    from config.env import load_env

    load_env()
    ensure_corpus()

    while True:
        documents = load_documents()
        questions = load_questions()
        ready = "ready" if CHOSEN_CONFIG.is_file() else "not optimised"
        print()
        print(
            box(
                "RAG CONFIGURATION STUDIO",
                [
                    "  1  Corpus     "
                    f"{len(documents):,} documents, {len(questions):,} labelled questions",
                    "  2  Optimise   find the configuration this corpus should use",
                    f"  3  Query      ask the engine  ({ready})",
                    "  4  Report     view the last run",
                    "",
                    "  q  Quit",
                ],
            )
        )
        choice = ask("\nchoose", "1").lower()
        if choice in ("q", "quit", "exit"):
            return
        {"1": screen_corpus, "2": screen_optimise, "3": screen_query, "4": screen_report}.get(
            choice, lambda: print("  ? unknown choice")
        )()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nbye")
        sys.exit(0)
