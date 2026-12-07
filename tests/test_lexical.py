from retrieval_backend.lexical import LexicalRetriever

_CORPUS = {
    "c1": "the quick brown fox jumps over the lazy dog",
    "c2": "a completely unrelated sentence about weather patterns",
    "c3": "another unrelated sentence about cooking recipes",
}


def _indexed_retriever() -> LexicalRetriever:
    retriever = LexicalRetriever()
    retriever.index(_CORPUS)
    return retriever


def test_exact_term_match_ranks_first():
    retriever = _indexed_retriever()
    results = retriever.retrieve("fox jumps", k=3)
    assert results[0].chunk_id == "c1"


def test_respects_k():
    retriever = _indexed_retriever()
    results = retriever.retrieve("fox jumps", k=1)
    assert len(results) == 1


def test_k_larger_than_corpus_does_not_crash():
    retriever = _indexed_retriever()
    results = retriever.retrieve("fox", k=100)
    assert len(results) == len(_CORPUS)


def test_retrieve_before_index_raises():
    retriever = LexicalRetriever()
    try:
        retriever.retrieve("anything", k=1)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_scores_are_descending():
    retriever = _indexed_retriever()
    results = retriever.retrieve("fox jumps dog", k=3)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
