from chunking.fixed_size import FixedSizeChunker
from search.profiler import (
    describe,
    phrasing_divergence,
    profile_corpus,
    term_saturation,
)

BOILERPLATE = "this agreement is made by and between the parties hereto whereas " * 8
DOCUMENTS = {
    "doc_a": BOILERPLATE + "termination for convenience upon ninety days notice " * 6,
    "doc_b": BOILERPLATE + "governing law of the state of delaware exclusive venue " * 6,
    "doc_c": BOILERPLATE + "licence grant royalty free perpetual irrevocable worldwide " * 6,
}


def test_term_saturation_detects_shared_boilerplate():
    saturated = term_saturation(DOCUMENTS)
    assert saturated > 0.30

    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    distinct = {f"doc_{w}": f"{w} " * 20 for w in words}
    assert term_saturation(distinct) == 0.0
    assert term_saturation(distinct) < saturated


def test_phrasing_divergence_is_higher_for_unrelated_documents():
    similar = {"a": "alpha beta gamma delta", "b": "alpha beta gamma epsilon"}
    different = {"a": "alpha beta gamma delta", "b": "omega psi chi phi"}
    assert phrasing_divergence(different) > phrasing_divergence(similar)


def test_phrasing_divergence_handles_degenerate_input():
    assert phrasing_divergence({}) == 0.0
    assert phrasing_divergence({"only": "one document"}) == 0.0


def test_profile_counts_chunks_over_the_whole_corpus():
    profile = profile_corpus("test", DOCUMENTS, FixedSizeChunker(), n_labels=3)
    assert profile.n_documents == 3
    assert profile.n_chunks > 0
    assert profile.phrasing_divergence is not None


def test_doc_size_stats_use_the_LABELLED_documents_only():
    documents = {"tiny": "a b c", **{f"big_{i}": "word " * 5000 for i in range(20)}}

    whole_corpus = profile_corpus("t", documents, FixedSizeChunker(), n_labels=1)
    labelled_only = profile_corpus(
        "t", documents, FixedSizeChunker(), labelled_doc_ids=["tiny"], n_labels=1
    )

    assert labelled_only.doc_chunk_counts == (1,)
    assert labelled_only.trivial_fraction(5) == 1.0
    assert whole_corpus.trivial_fraction(5) < 0.2


def test_describe_flags_the_trivial_regime():
    documents = {f"tiny_{i}": "a b c" for i in range(5)}
    profile = profile_corpus("t", documents, FixedSizeChunker(), n_labels=5)
    text = describe(profile, k=5)
    assert "composition artifact" in text
    assert "Stratify" in text


def test_describe_flags_a_thin_label_set():
    profile = profile_corpus("t", DOCUMENTS, FixedSizeChunker(), n_labels=36)
    text = describe(profile, k=5)
    assert "below the ~150 floor" in text
    assert "300" in text


def test_describe_never_recommends_a_config_below_the_floor():
    profile = profile_corpus("t", DOCUMENTS, FixedSizeChunker(), n_labels=36)
    text = describe(profile, k=5).lower()
    assert "recommended configuration" not in text
    assert "winner" not in text
