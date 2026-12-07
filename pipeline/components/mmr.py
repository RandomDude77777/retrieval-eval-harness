from __future__ import annotations

import numpy as np

from retrieval_backend.base import RetrievedChunk

_MODEL = "BAAI/bge-small-en-v1.5"
_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class MMRReranker:

    def __init__(self, lambda_: float = 0.5, model_name: str = _MODEL) -> None:
        if not 0.0 <= lambda_ <= 1.0:
            raise ValueError(f"lambda must be in [0, 1], got {lambda_}")
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self._lambda = lambda_

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        texts: dict[str, str],
        k: int,
    ) -> list[RetrievedChunk]:
        """Maximal marginal relevance, greedy. rel(i) = e_i · e_q and
        sim(i, j) = e_i · e_j for the embeddings e. The first pick is argmax rel(i);
        each later pick from the remaining candidates is

            argmax_i  λ · rel(i) - (1 - λ) · max_{j ∈ S} sim(i, j)

        where S is the set already picked. Ties go to the lower index.
        """
        scorable = [c for c in candidates if c.chunk_id in texts]
        if len(scorable) <= 1:
            return candidates[:k]

        query_vec = self._model.encode(
            _QUERY_INSTRUCTION + query, normalize_embeddings=True, convert_to_numpy=True
        )
        doc_vecs = self._model.encode(
            [texts[c.chunk_id] for c in scorable],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        relevance = doc_vecs @ query_vec
        similarity = doc_vecs @ doc_vecs.T

        selected: list[int] = []
        remaining = set(range(len(scorable)))
        limit = min(k, len(scorable))

        while len(selected) < limit:
            if not selected:
                best = max(remaining, key=lambda i: (relevance[i], -i))
            else:
                sel = np.array(selected)

                def mmr_score(i: int) -> float:
                    redundancy = float(similarity[i, sel].max())
                    return self._lambda * float(relevance[i]) - (1.0 - self._lambda) * redundancy

                best = max(remaining, key=lambda i: (mmr_score(i), -i))
            selected.append(best)
            remaining.discard(best)

        return [
            RetrievedChunk(chunk_id=scorable[i].chunk_id, score=float(relevance[i]))
            for i in selected
        ]
