from pathlib import Path

from chunking.base import DEFAULT_OVERLAP_THRESHOLD, Chunk, Chunker, covers_span

_DOCUMENTS_DIR = Path("corpora/ugly/cuad/documents")


def load_cuad_documents(limit: int | None = None) -> dict[str, str]:
    paths = sorted(_DOCUMENTS_DIR.glob("*.txt"))
    if limit is not None:
        paths = paths[:limit]
    return {p.stem: p.read_text(encoding="utf-8") for p in paths}


def chunk_corpus(
    documents: dict[str, str], chunker: Chunker
) -> tuple[dict[str, str], dict[str, tuple[str, Chunk]]]:
    corpus: dict[str, str] = {}
    chunk_index: dict[str, tuple[str, Chunk]] = {}
    for doc_id, text in documents.items():
        for i, chunk in enumerate(chunker.chunk(text)):
            chunk_id = f"{doc_id}::{i}"
            corpus[chunk_id] = chunk.text
            chunk_index[chunk_id] = (doc_id, chunk)
    return corpus, chunk_index


def resolve_gold_span_to_chunk_ids(
    chunk_index: dict[str, tuple[str, Chunk]],
    source_doc_id: str,
    gold_start: int,
    gold_end: int,
    threshold: float = DEFAULT_OVERLAP_THRESHOLD,
) -> list[str]:
    return [
        chunk_id
        for chunk_id, (doc_id, chunk) in chunk_index.items()
        if doc_id == source_doc_id and covers_span(chunk, gold_start, gold_end, threshold)
    ]
