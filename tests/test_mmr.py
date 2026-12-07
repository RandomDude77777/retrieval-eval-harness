import pytest

from retrieval_backend.base import RetrievedChunk

pytest.importorskip("sentence_transformers")

from pipeline.components.mmr import MMRReranker  # noqa: E402

TEXTS = {
    "gov_a": "The agreement is governed by the laws of the State of Delaware.",
    "gov_b": "This agreement shall be governed by Delaware state law.",
    "gov_c": "Governed by the laws of Delaware, this agreement and all disputes.",
    "term": "Either party may terminate this agreement upon ninety days written notice.",
}
CANDIDATES = [RetrievedChunk(chunk_id=cid, score=1.0) for cid in TEXTS]
QUERY = "governing law and termination"


@pytest.fixture(scope="module")
def balanced():
    return MMRReranker(lambda_=0.5)


def test_pure_relevance_returns_near_duplicates(balanced):
    out = MMRReranker(lambda_=1.0).rerank(QUERY, CANDIDATES, TEXTS, k=2)
    ids = [c.chunk_id for c in out]
    assert all(i.startswith("gov_") for i in ids), ids


def test_diversity_surfaces_the_distinct_clause(balanced):
    ids = [c.chunk_id for c in balanced.rerank(QUERY, CANDIDATES, TEXTS, k=2)]
    assert "term" in ids
    assert sum(1 for i in ids if i.startswith("gov_")) == 1


def test_never_invents_chunk_ids(balanced):
    ids = {c.chunk_id for c in balanced.rerank(QUERY, CANDIDATES, TEXTS, k=4)}
    assert ids <= set(TEXTS)


def test_is_deterministic(balanced):
    first = [c.chunk_id for c in balanced.rerank(QUERY, CANDIDATES, TEXTS, k=3)]
    second = [c.chunk_id for c in balanced.rerank(QUERY, CANDIDATES, TEXTS, k=3)]
    assert first == second


def test_handles_degenerate_inputs(balanced):
    assert balanced.rerank(QUERY, [], TEXTS, k=5) == []
    single = [RetrievedChunk(chunk_id="gov_a", score=1.0)]
    assert len(balanced.rerank(QUERY, single, TEXTS, k=5)) == 1
    unknown = CANDIDATES + [RetrievedChunk(chunk_id="ghost", score=9.9)]
    assert "ghost" not in {c.chunk_id for c in balanced.rerank(QUERY, unknown, TEXTS, k=4)}


def test_lambda_is_validated():
    with pytest.raises(ValueError, match=r"lambda must be in \[0, 1\]"):
        MMRReranker(lambda_=1.5)


def test_returns_at_most_k(balanced):
    assert len(balanced.rerank(QUERY, CANDIDATES, TEXTS, k=2)) == 2
    assert len(balanced.rerank(QUERY, CANDIDATES, TEXTS, k=99)) == len(CANDIDATES)
