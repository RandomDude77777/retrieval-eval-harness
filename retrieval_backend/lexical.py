import bm25s

from retrieval_backend.base import Retriever, RetrievedChunk


class LexicalRetriever(Retriever):
    def __init__(self):
        self._bm25 = bm25s.BM25()
        self._chunk_ids: list[str] = []

    def index(self, chunks: dict[str, str]) -> None:
        self._chunk_ids = list(chunks.keys())
        texts = [chunks[chunk_id] for chunk_id in self._chunk_ids]
        corpus_tokens = bm25s.tokenize(texts, stopwords="en", show_progress=False)
        self._bm25.index(corpus_tokens, show_progress=False)

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if not self._chunk_ids:
            raise RuntimeError("index() must be called before retrieve()")

        query_tokens = bm25s.tokenize(query, stopwords="en", show_progress=False)
        k = min(k, len(self._chunk_ids))
        results = self._bm25.retrieve(
            query_tokens, corpus=self._chunk_ids, k=k, show_progress=False
        )
        return [
            RetrievedChunk(chunk_id=results.documents[0, i], score=float(results.scores[0, i]))
            for i in range(results.documents.shape[1])
        ]
