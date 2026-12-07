import csv
import time
from datetime import date
from pathlib import Path

from eval.metrics import reciprocal_rank, recall_at_k
from retrieval_backend.base import Retriever

_FIELDNAMES = [
    "query_id",
    "latency_ms",
    "recall_at_k",
    "reciprocal_rank",
    "gold_chunk_ids",
    "gold_doc",
    "gold_doc_chunks",
    "top_chunk_id",
]


def run(
    retriever: Retriever,
    arm_name: str,
    corpus_name: str,
    corpus: dict[str, str],
    queries: list[tuple[str, str]],
    k: int,
    results_root: Path = Path("results"),
) -> Path:
    retriever.index(corpus)

    doc_chunk_counts: dict[str, int] = {}
    for chunk_id in corpus:
        doc_chunk_counts[chunk_id.split("::")[0]] = (
            doc_chunk_counts.get(chunk_id.split("::")[0], 0) + 1
        )

    run_dir = results_root / f"{date.today().isoformat()}_{corpus_name}_{arm_name}"
    run_dir.mkdir(parents=True, exist_ok=False)

    csv_path = run_dir / "raw.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDNAMES)
        writer.writeheader()
        for query_id, (question, gold_chunk_ids) in enumerate(queries):
            start = time.perf_counter()
            retrieved = retriever.retrieve(question, k)
            latency_ms = (time.perf_counter() - start) * 1000
            retrieved_ids = [r.chunk_id for r in retrieved]

            gold_set = (
                {gold_chunk_ids} if isinstance(gold_chunk_ids, str) else set(gold_chunk_ids)
            )
            gold_doc = sorted(gold_set)[0].split("::")[0] if gold_set else ""

            writer.writerow({
                "query_id": query_id,
                "latency_ms": round(latency_ms, 3),
                "recall_at_k": recall_at_k(retrieved_ids, gold_chunk_ids, k),
                "reciprocal_rank": reciprocal_rank(retrieved_ids, gold_chunk_ids),
                "gold_chunk_ids": "|".join(sorted(gold_set)),
                "gold_doc": gold_doc,
                "gold_doc_chunks": doc_chunk_counts.get(gold_doc, 0),
                "top_chunk_id": retrieved_ids[0] if retrieved_ids else "",
            })

    return csv_path
