from retrieval_backend.base import Retriever, RetrievedChunk
from retrieval_backend.dense import DenseRetriever
from retrieval_backend.lexical import LexicalRetriever

_RRF_K = 60
_CANDIDATE_DEPTH = 100


def reciprocal_rank_fusion(
    rankings: list[list[RetrievedChunk]], k_rrf: int = _RRF_K
) -> list[RetrievedChunk]:
    """Reciprocal rank fusion:

        score(d) = Σ_{r ∈ rankings, d ∈ r} 1 / (k_rrf + rank_r(d)),   rank 1-indexed

    Returns every id that appears in any ranking, sorted by score descending;
    ties keep first-seen order.
    """
    fused_scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + 1.0 / (
                k_rrf + rank
            )
    ordered = sorted(fused_scores.items(), key=lambda item: -item[1])
    return [RetrievedChunk(chunk_id=chunk_id, score=score) for chunk_id, score in ordered]


class HybridRetriever(Retriever):
    def __init__(
        self,
        dense: Retriever | None = None,
        lexical: Retriever | None = None,
        k_rrf: int = _RRF_K,
        candidate_depth: int = _CANDIDATE_DEPTH,
    ):
        self._dense = dense if dense is not None else DenseRetriever()
        self._lexical = lexical if lexical is not None else LexicalRetriever()
        self._k_rrf = k_rrf
        self._candidate_depth = candidate_depth
        self._corpus_size = 0

    @classmethod
    def from_indexed(
        cls,
        dense: Retriever,
        lexical: Retriever,
        corpus_size: int,
        k_rrf: int = _RRF_K,
        candidate_depth: int = _CANDIDATE_DEPTH,
    ) -> "HybridRetriever":
        instance = cls(
            dense=dense, lexical=lexical, k_rrf=k_rrf, candidate_depth=candidate_depth
        )
        instance._corpus_size = corpus_size
        return instance

    def index(self, chunks: dict[str, str]) -> None:
        self._dense.index(chunks)
        self._lexical.index(chunks)
        self._corpus_size = len(chunks)

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if self._corpus_size == 0:
            raise RuntimeError("index() must be called before retrieve()")

        candidate_k = min(self._candidate_depth, self._corpus_size)
        dense_ranking = self._dense.retrieve(query, candidate_k)
        lexical_ranking = self._lexical.retrieve(query, candidate_k)
        fused = reciprocal_rank_fusion([dense_ranking, lexical_ranking], self._k_rrf)
        return fused[:k]
