import re

from retrieval_backend.base import Retriever, RetrievedChunk

_PROPER_NOUN_RUN = re.compile(r"\b[A-Z][\w&.,'-]*(?:\s+[A-Z][\w&.,'-]*)*\b")


def strip_proper_nouns(query: str) -> str:
    stripped = _PROPER_NOUN_RUN.sub("", query)
    return re.sub(r"\s+", " ", stripped).strip()


class L1ScopedRetriever(Retriever):
    def __init__(self, base_retriever: Retriever, stage2_retriever: Retriever | None = None):
        self._base = base_retriever
        self._stage2 = stage2_retriever if stage2_retriever is not None else type(base_retriever)()
        self._corpus: dict[str, str] = {}
        self._doc_chunk_ids: dict[str, list[str]] = {}

    def index(self, chunks: dict[str, str]) -> None:
        self._base.index(chunks)
        self._corpus = chunks
        self._doc_chunk_ids = {}
        for chunk_id in chunks:
            doc_id = chunk_id.split("::")[0]
            self._doc_chunk_ids.setdefault(doc_id, []).append(chunk_id)

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        coarse = self._base.retrieve(query, 1)
        if not coarse:
            return []
        target_doc = coarse[0].chunk_id.split("::")[0]
        doc_chunk_ids = self._doc_chunk_ids.get(target_doc, [])
        if not doc_chunk_ids:
            return coarse[:k]

        scoped_corpus = {cid: self._corpus[cid] for cid in doc_chunk_ids}
        stripped_query = strip_proper_nouns(query)
        if not stripped_query:
            stripped_query = query

        self._stage2.index(scoped_corpus)
        return self._stage2.retrieve(stripped_query, k)
