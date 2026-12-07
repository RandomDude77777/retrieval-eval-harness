from chunking.base import Chunk, covers_span
from chunking.fixed_size import FixedSizeChunker
from chunking.recursive import RecursiveChunker
from chunking.structure_aware import StructureAwareChunker


def _assert_offsets_reconstruct(text: str, chunks: list[Chunk]) -> None:
    for c in chunks:
        assert text[c.start : c.end] == c.text, f"offset mismatch for chunk {c!r}"


def test_fixed_size_offsets_reconstruct():
    text = "one two three four five six seven eight nine ten"
    chunker = FixedSizeChunker(window_words=4, overlap_words=1)
    chunks = chunker.chunk(text)
    _assert_offsets_reconstruct(text, chunks)


def test_fixed_size_window_and_overlap_counts():
    text = " ".join(f"w{i}" for i in range(10))
    chunker = FixedSizeChunker(window_words=4, overlap_words=1)
    chunks = chunker.chunk(text)
    assert len(chunks) == 3
    assert chunks[0].text.split() == ["w0", "w1", "w2", "w3"]
    assert chunks[1].text.split() == ["w3", "w4", "w5", "w6"]
    assert chunks[2].text.split() == ["w6", "w7", "w8", "w9"]


def test_fixed_size_empty_text():
    assert FixedSizeChunker().chunk("") == []


def test_fixed_size_rejects_overlap_ge_window():
    try:
        FixedSizeChunker(window_words=10, overlap_words=10)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_recursive_offsets_reconstruct():
    text = (
        "Short first paragraph.\n\n"
        + "A much longer second paragraph that repeats itself. " * 20
        + "\n\nShort last paragraph."
    )
    chunker = RecursiveChunker(max_words=30)
    chunks = chunker.chunk(text)
    _assert_offsets_reconstruct(text, chunks)


def test_recursive_keeps_short_paragraphs_whole():
    text = "First short paragraph.\n\nSecond short paragraph."
    chunker = RecursiveChunker(max_words=50)
    chunks = chunker.chunk(text)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_recursive_drops_whitespace_only_fragments():
    text = "First real paragraph with enough words to stand alone here." + (
        "\n\n\n\n" + "Second real paragraph, also with plenty of words in it."
    )
    chunker = RecursiveChunker(max_words=5)
    chunks = chunker.chunk(text)
    _assert_offsets_reconstruct(text, chunks)
    for c in chunks:
        assert c.text.strip(), f"got a whitespace-only chunk: {c!r}"


def test_recursive_splits_long_paragraph():
    text = "word " * 500
    chunker = RecursiveChunker(max_words=50)
    chunks = chunker.chunk(text)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text.split()) <= 60


def test_structure_aware_splits_on_numbered_clauses():
    text = (
        "PREAMBLE text before any clause.\n"
        "1. First clause about indemnification.\n"
        "2. Second clause about termination.\n"
        "2.1 A sub-clause with more detail.\n"
    )
    chunker = StructureAwareChunker()
    chunks = chunker.chunk(text)
    _assert_offsets_reconstruct(text, chunks)
    assert len(chunks) == 4
    assert chunks[0].text.startswith("PREAMBLE")
    assert chunks[1].text.startswith("1.")
    assert chunks[2].text.startswith("2.")
    assert chunks[3].text.startswith("2.1")


def test_structure_aware_no_markers_returns_whole_text():
    text = "Just plain prose with no numbering at all."
    chunker = StructureAwareChunker()
    chunks = chunker.chunk(text)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_covers_span_true_when_fully_inside():
    chunk = Chunk(text="hello world", start=10, end=21)
    assert covers_span(chunk, 12, 17) is True


def test_covers_span_partial_overlap_judged_by_threshold():
    chunk = Chunk(text="hello world", start=10, end=21)
    assert covers_span(chunk, 5, 15, threshold=0.5) is True
    assert covers_span(chunk, 5, 15, threshold=0.75) is False
    assert covers_span(chunk, 5, 15, threshold=1.0) is False


def test_covers_span_false_when_barely_overlapping():
    chunk = Chunk(text="hello world", start=10, end=21)
    assert covers_span(chunk, 0, 11, threshold=0.5) is False
    assert covers_span(chunk, 100, 200, threshold=0.5) is False


def test_overlap_fraction_partial_and_full():
    from chunking.base import overlap_fraction
    chunk = Chunk(text="x" * 100, start=100, end=200)
    assert overlap_fraction(chunk, 120, 180) == 1.0
    assert overlap_fraction(chunk, 150, 250) == 0.5
    assert overlap_fraction(chunk, 0, 50) == 0.0
    assert overlap_fraction(chunk, 180, 180) == 0.0


def test_covers_span_threshold_admits_straddling_spans():
    chunk = Chunk(text="x" * 100, start=100, end=200)
    assert covers_span(chunk, 150, 250, threshold=0.5) is True
    assert covers_span(chunk, 150, 250, threshold=1.0) is False
    assert covers_span(chunk, 190, 290, threshold=0.5) is False


def test_covers_span_default_is_not_full_containment():
    from chunking.base import DEFAULT_OVERLAP_THRESHOLD
    assert DEFAULT_OVERLAP_THRESHOLD < 1.0
    chunk = Chunk(text="x" * 100, start=0, end=100)
    assert covers_span(chunk, 50, 150) is True
