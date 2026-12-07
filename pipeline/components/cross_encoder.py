from __future__ import annotations

from retrieval_backend.base import RetrievedChunk

_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:

    def __init__(self, model_name: str = _MODEL, batch_size: int = 32) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name)
        self._batch_size = batch_size

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        texts: dict[str, str],
        k: int,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        scorable = [c for c in candidates if c.chunk_id in texts]
        if not scorable:
            return candidates[:k]

        pairs = [(query, texts[c.chunk_id]) for c in scorable]
        scores = self._model.predict(pairs, batch_size=self._batch_size)

        rescored = [
            RetrievedChunk(chunk_id=c.chunk_id, score=float(s))
            for c, s in zip(scorable, scores)
        ]
        rescored.sort(key=lambda c: (-c.score, c.chunk_id))
        return rescored
