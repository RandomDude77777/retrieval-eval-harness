from chunking.base import Chunk, Chunker, word_offsets


class FixedSizeChunker(Chunker):
    def __init__(self, window_words: int = 300, overlap_words: int = 75):
        if overlap_words >= window_words:
            raise ValueError("overlap_words must be smaller than window_words")
        self._window = window_words
        self._overlap = overlap_words

    def chunk(self, text: str) -> list[Chunk]:
        words = word_offsets(text)
        if not words:
            return []

        chunks = []
        step = self._window - self._overlap
        idx = 0
        while idx < len(words):
            window = words[idx : idx + self._window]
            start, end = window[0][0], window[-1][1]
            chunks.append(Chunk(text=text[start:end], start=start, end=end))
            if idx + self._window >= len(words):
                break
            idx += step
        return chunks
