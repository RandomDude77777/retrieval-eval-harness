from chunking.density_snap import DensitySnapChunker


def _assert_offsets_reconstruct(text: str, chunks) -> None:
    for c in chunks:
        assert text[c.start : c.end] == c.text, f"offset mismatch for chunk {c!r}"


def test_offsets_reconstruct():
    text = ("word " * 50) + "\n\n\n\n" + ("word " * 50)
    chunker = DensitySnapChunker(window_words=40, search_radius=100, density_window=10)
    chunks = chunker.chunk(text)
    _assert_offsets_reconstruct(text, chunks)


def test_snaps_to_nearby_blank_run_when_sharp_enough():
    part_a = "alpha " * 42
    gap = "\n\n\n\n\n\n\n\n"
    part_b = "beta " * 42
    text = part_a + gap + part_b

    chunker = DensitySnapChunker(
        window_words=42, search_radius=60, density_window=10, sharpness_threshold=0.3
    )
    chunks = chunker.chunk(text)
    _assert_offsets_reconstruct(text, chunks)
    assert len(chunks) == 2
    boundary = chunks[0].end
    gap_start = len(part_a)
    gap_end = len(part_a) + len(gap)
    assert gap_start <= boundary <= gap_end, f"boundary {boundary} not in gap [{gap_start}:{gap_end}]"


def test_does_not_snap_when_threshold_too_strict():
    part_a = "alpha " * 42
    gap = "\n\n\n\n\n\n\n\n"
    part_b = "beta " * 42
    text = part_a + gap + part_b

    chunker = DensitySnapChunker(
        window_words=42, search_radius=60, density_window=10, sharpness_threshold=1.01
    )
    chunks = chunker.chunk(text)
    _assert_offsets_reconstruct(text, chunks)
    from chunking.base import word_offsets
    words = word_offsets(text)
    naive_pos = words[41][1]
    assert chunks[0].end == naive_pos


def test_snap_is_character_based_not_line_based():
    part_a = "alpha " * 42
    gap = " " * 40
    part_b = "beta " * 42
    text = part_a + gap + part_b

    chunker = DensitySnapChunker(
        window_words=42, search_radius=60, density_window=10, sharpness_threshold=0.3
    )
    chunks = chunker.chunk(text)
    _assert_offsets_reconstruct(text, chunks)
    boundary = chunks[0].end
    gap_start = len(part_a)
    gap_end = len(part_a) + len(gap)
    assert gap_start <= boundary <= gap_end


def test_short_document_returns_single_chunk():
    text = "just a few words here"
    chunker = DensitySnapChunker(window_words=300)
    chunks = chunker.chunk(text)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_empty_text():
    assert DensitySnapChunker().chunk("") == []
