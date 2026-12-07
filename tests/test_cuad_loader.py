from chunking.fixed_size import FixedSizeChunker
from corpora.ugly.cuad.loader import chunk_corpus, resolve_gold_span_to_chunk_ids

_DOCS = {
    "doc_a": "one two three four five six seven eight nine ten",
    "doc_b": "alpha beta gamma delta epsilon zeta eta theta",
}


def test_chunk_corpus_produces_prefixed_chunk_ids():
    corpus, chunk_index = chunk_corpus(_DOCS, FixedSizeChunker(window_words=4, overlap_words=1))
    assert all(cid.startswith("doc_a::") or cid.startswith("doc_b::") for cid in corpus)
    assert set(corpus.keys()) == set(chunk_index.keys())


def test_chunk_corpus_offsets_reconstruct_against_source_doc():
    corpus, chunk_index = chunk_corpus(_DOCS, FixedSizeChunker(window_words=4, overlap_words=1))
    for chunk_id, (doc_id, chunk) in chunk_index.items():
        source_text = _DOCS[doc_id]
        assert source_text[chunk.start : chunk.end] == chunk.text
        assert corpus[chunk_id] == chunk.text


def test_resolve_gold_span_finds_containing_chunk():
    _, chunk_index = chunk_corpus(_DOCS, FixedSizeChunker(window_words=4, overlap_words=1))
    matches = resolve_gold_span_to_chunk_ids(chunk_index, "doc_a", 0, 3)
    assert len(matches) >= 1
    for chunk_id in matches:
        doc_id, chunk = chunk_index[chunk_id]
        assert doc_id == "doc_a"
        assert chunk.start <= 0 and 3 <= chunk.end


def test_resolve_gold_span_only_matches_correct_source_doc():
    _, chunk_index = chunk_corpus(_DOCS, FixedSizeChunker(window_words=4, overlap_words=1))
    matches = resolve_gold_span_to_chunk_ids(chunk_index, "doc_b", 0, 5)
    for chunk_id in matches:
        doc_id, _ = chunk_index[chunk_id]
        assert doc_id == "doc_b"


def test_resolve_gold_span_no_match_outside_any_chunk():
    _, chunk_index = chunk_corpus(_DOCS, FixedSizeChunker(window_words=4, overlap_words=1))
    matches = resolve_gold_span_to_chunk_ids(chunk_index, "doc_a", 9999, 10005)
    assert matches == []
