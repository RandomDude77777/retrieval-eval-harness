import csv
import json
from pathlib import Path

from chunking.fixed_size import FixedSizeChunker
from corpora.ugly.cuad.loader import (
    chunk_corpus,
    load_cuad_documents,
    resolve_gold_span_to_chunk_ids,
)
from eval.plot import plot_multichannel
from eval.runner import run as run_arm
from retrieval_backend.dense import DenseRetriever
from retrieval_backend.hybrid import HybridRetriever
from retrieval_backend.lexical import LexicalRetriever

K = 5


def load_queries(chunk_index: dict) -> list[tuple[str, set[str]]]:
    questions = [json.loads(line) for line in open("corpora/ugly/cuad/questions.jsonl")]
    queries = []
    for q in questions:
        start, end = q["gold_span"]
        valid_ids = resolve_gold_span_to_chunk_ids(chunk_index, q["source_doc_id"], start, end)
        if not valid_ids:
            print(f"WARNING: no covering chunk for: {q['question'][:60]!r} — skipped")
            continue
        queries.append((q["question"], set(valid_ids)))
    return queries


def summarize(csv_path: Path) -> dict:
    rows = list(csv.DictReader(open(csv_path)))
    n = len(rows)

    def recall_at(k: int) -> float:
        hits = 0
        for row in rows:
            rr = float(row["reciprocal_rank"])
            if rr > 0 and round(1 / rr) <= k:
                hits += 1
        return hits / n

    return {
        "n": n,
        "recall@1": recall_at(1),
        "recall@3": recall_at(3),
        "recall@5": recall_at(5),
        "mrr": sum(float(r["reciprocal_rank"]) for r in rows) / n,
        "mean_latency_ms": sum(float(r["latency_ms"]) for r in rows) / n,
    }


def main() -> None:
    docs = load_cuad_documents()
    corpus, chunk_index = chunk_corpus(docs, FixedSizeChunker())
    print(f"{len(docs)} docs -> {len(corpus)} chunks")

    queries = load_queries(chunk_index)
    print(f"{len(queries)} queries ready")

    results_root = Path("results")
    arms = {
        "dense": DenseRetriever(),
        "lexical": LexicalRetriever(),
        "hybrid": HybridRetriever(),
    }

    summaries = {}
    for arm_name, retriever in arms.items():
        print(f"--- running {arm_name} ---")
        csv_path = run_arm(
            retriever=retriever,
            arm_name=arm_name,
            corpus_name="cuad",
            corpus=corpus,
            queries=queries,
            k=K,
            results_root=results_root,
        )
        summary = summarize(csv_path)
        summaries[arm_name] = summary
        print(arm_name, summary)

        png_path = csv_path.parent / "plot.png"
        plot_multichannel(csv_path, png_path)
        print("wrote", png_path)

    print()
    print("=== SUMMARY ===")
    for arm_name, s in summaries.items():
        print(arm_name, s)


if __name__ == "__main__":
    main()
