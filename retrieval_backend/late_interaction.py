import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval_backend.base import Retriever, RetrievedChunk


class LateInteractionRetriever(Retriever):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self._model = SentenceTransformer(model_name)
        self._chunk_ids: list[str] = []
        self._chunk_token_embeddings: list[np.ndarray] = []

    def index(self, chunks: dict[str, str]) -> None:
        self._chunk_ids = list(chunks.keys())
        texts = [chunks[cid] for cid in self._chunk_ids]
        raw = self._model.encode(texts, output_value="token_embeddings", show_progress_bar=False)
        self._chunk_token_embeddings = [self._normalize(t.cpu().numpy()) for t in raw]

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if not self._chunk_ids:
            raise RuntimeError("index() must be called before retrieve()")

        query_tokens = self._normalize(
            self._model.encode(query, output_value="token_embeddings", show_progress_bar=False)
            .cpu()
            .numpy()
        )

        scores = []
        for chunk_tokens in self._chunk_token_embeddings:
            sim = query_tokens @ chunk_tokens.T
            maxsim = sim.max(axis=1).sum()
            scores.append(float(maxsim))

        k = min(k, len(self._chunk_ids))
        top_idx = np.argsort(scores)[::-1][:k]
        return [
            RetrievedChunk(chunk_id=self._chunk_ids[i], score=scores[i]) for i in top_idx
        ]

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms
