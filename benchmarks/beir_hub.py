from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

@dataclass(frozen=True)
class BeirDataset:
    name: str
    domain: str
    licence: str
    notes: str


DATASETS: dict[str, BeirDataset] = {
    "scifact": BeirDataset(
        "scifact",
        "scientific claim verification",
        "CC BY-NC 2.0",
        "5,183 abstracts, 1,109 queries. Claims are phrased quite unlike the "
        "abstracts supporting them — a vocabulary-gap corpus. NON-COMMERCIAL.",
    ),
    "nfcorpus": BeirDataset(
        "nfcorpus",
        "medical / nutrition",
        "see NFCorpus source terms",
        "3,633 documents, 3,237 queries, 12,334 qrels. Non-expert queries "
        "against technical medical writing — the widest vocabulary gap here, "
        "and many weakly-relevant documents per query.",
    ),
    "fiqa": BeirDataset(
        "fiqa",
        "financial opinion (forum prose)",
        "see FiQA-2018 terms",
        "Informal financial discussion. A useful contrast with T2-RAGBench, "
        "which is formal filings in the same subject area.",
    ),
    "trec-covid": BeirDataset(
        "trec-covid",
        "biomedical research",
        "see TREC-COVID terms",
        "Long documents with high inter-document term overlap.",
    ),
}


def available() -> list[str]:
    return sorted(DATASETS)


def load(
    name: str,
    limit_documents: int | None = None,
    max_queries: int | None = None,
    min_score: int = 1,
) -> tuple[dict[str, str], list[tuple[str, frozenset[str]]]]:
    if name not in DATASETS:
        raise ValueError(f"unknown BEIR dataset {name!r}; available: {available()}")

    from datasets import load_dataset

    corpus_rows = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    query_rows = load_dataset(f"BeIR/{name}", "queries", split="queries")
    qrel_rows = load_dataset(f"BeIR/{name}-qrels", split="test")

    documents: dict[str, str] = {}
    for row in corpus_rows:
        if limit_documents is not None and len(documents) >= limit_documents:
            break
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        if not text:
            continue
        documents[str(row["_id"])] = f"{title}\n\n{text}" if title else text

    gold: dict[str, set[str]] = defaultdict(set)
    for row in qrel_rows:
        if int(row["score"]) >= min_score:
            gold[str(row["query-id"])].add(str(row["corpus-id"]))

    query_text = {str(r["_id"]): r["text"] for r in query_rows}

    labelled: list[tuple[str, frozenset[str]]] = []
    for query_id, doc_ids in gold.items():
        present = {d for d in doc_ids if d in documents}
        if not present or query_id not in query_text:
            continue
        labelled.append((query_text[query_id], frozenset(present)))
        if max_queries is not None and len(labelled) >= max_queries:
            break

    if not labelled:
        raise RuntimeError(
            f"{name}: no query retained a gold document after filtering. "
            f"limit_documents={limit_documents} is probably too small — the "
            f"corpus is truncated before qrels are matched."
        )
    return documents, labelled
