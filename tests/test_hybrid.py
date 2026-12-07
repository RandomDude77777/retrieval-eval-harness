from retrieval_backend.base import RetrievedChunk
from retrieval_backend.hybrid import HybridRetriever, reciprocal_rank_fusion
from tests._fakes import FakeRetriever


def test_rrf_hand_computed_fixture():
    ranking_a = [RetrievedChunk("x", 0.9), RetrievedChunk("y", 0.5), RetrievedChunk("z", 0.1)]
    ranking_b = [RetrievedChunk("y", 0.8), RetrievedChunk("z", 0.6), RetrievedChunk("x", 0.2)]

    fused = reciprocal_rank_fusion([ranking_a, ranking_b], k_rrf=60)
    fused_ids = [c.chunk_id for c in fused]

    expected_scores = {
        "x": 1 / 61 + 1 / 63,
        "y": 1 / 62 + 1 / 61,
        "z": 1 / 63 + 1 / 62,
    }
    assert fused_ids == ["y", "x", "z"]
    for chunk in fused:
        assert abs(chunk.score - expected_scores[chunk.chunk_id]) < 1e-12


def test_rrf_ignores_raw_scores_only_rank_matters():
    ranking_a = [RetrievedChunk("p", 1000.0), RetrievedChunk("q", 0.0001)]
    ranking_b = [RetrievedChunk("p", 0.5), RetrievedChunk("q", 0.4)]
    fused = reciprocal_rank_fusion([ranking_a, ranking_b], k_rrf=60)
    assert [c.chunk_id for c in fused] == ["p", "q"]
    assert fused[0].score == 2 / 61
    assert fused[1].score == 2 / 62


def test_rrf_single_ranking_preserves_order():
    ranking = [RetrievedChunk("a", 5.0), RetrievedChunk("b", 3.0), RetrievedChunk("c", 1.0)]
    fused = reciprocal_rank_fusion([ranking], k_rrf=60)
    assert [c.chunk_id for c in fused] == ["a", "b", "c"]


def test_hybrid_retriever_fuses_fake_sub_retrievers():
    dense = FakeRetriever(ranking=["c1", "c2", "c3"])
    lexical = FakeRetriever(ranking=["c3", "c1", "c2"])
    hybrid = HybridRetriever(dense=dense, lexical=lexical)

    corpus = {"c1": "x", "c2": "y", "c3": "z"}
    hybrid.index(corpus)
    results = hybrid.retrieve("query", k=3)

    result_ids = [r.chunk_id for r in results]
    assert result_ids == ["c1", "c3", "c2"]


def test_hybrid_retrieve_before_index_raises():
    hybrid = HybridRetriever(dense=FakeRetriever(), lexical=FakeRetriever())
    try:
        hybrid.retrieve("anything", k=1)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
