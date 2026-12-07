from retrieval_backend.base import Retriever, RetrievedChunk


class FakeRetriever(Retriever):
    def __init__(self, ranking: list[str] | None = None):
        self._ranking = ranking

    def index(self, chunks: dict[str, str]) -> None:
        if self._ranking is None:
            self._ranking = list(chunks.keys())

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        top = self._ranking[:k]
        return [
            RetrievedChunk(chunk_id=chunk_id, score=1.0 / (i + 1))
            for i, chunk_id in enumerate(top)
        ]
