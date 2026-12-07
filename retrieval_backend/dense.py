import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval_backend.base import Retriever, RetrievedChunk

_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class DenseRetriever(Retriever):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self._model = SentenceTransformer(model_name)
        self._chunk_ids: list[str] = []
        self._embeddings: np.ndarray | None = None

    def index(self, chunks: dict[str, str]) -> None:
        self._chunk_ids = list(chunks.keys())
        texts = [chunks[chunk_id] for chunk_id in self._chunk_ids]
        self._embeddings = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if self._embeddings is None:
            raise RuntimeError("index() must be called before retrieve()")

        query_vec = self._model.encode(
            _QUERY_INSTRUCTION + query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        scores = self._embeddings @ query_vec
        top_k = np.argsort(-scores)[:k]
        return [
            RetrievedChunk(chunk_id=self._chunk_ids[i], score=float(scores[i]))
            for i in top_k
        ]
