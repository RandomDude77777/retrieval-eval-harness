from chunking.base import Chunk, Chunker

_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", " "]


class RecursiveChunker(Chunker):
    def __init__(self, max_words: int = 200):
        self._max_words = max_words

    def chunk(self, text: str) -> list[Chunk]:
        return [c for c in self._split(text, 0, _SEPARATORS) if c.text.strip()]

    def _word_count(self, s: str) -> int:
        return len(s.split())

    def _split(self, text: str, offset: int, separators: list[str]) -> list[Chunk]:
        if not text.strip():
            return []
        if self._word_count(text) <= self._max_words:
            return [Chunk(text=text, start=offset, end=offset + len(text))]

        if not separators:
            return self._hard_cut(text, offset)

        sep = separators[0]
        pieces = self._split_keep_separator(text, sep)
        if len(pieces) == 1:
            return self._split(text, offset, separators[1:])

        chunks: list[Chunk] = []
        cursor = offset
        buffer = ""
        buffer_start = cursor
        for piece in pieces:
            candidate = buffer + piece
            if self._word_count(candidate) <= self._max_words:
                buffer = candidate
            else:
                if buffer:
                    chunks.extend(self._split(buffer, buffer_start, separators[1:]))
                buffer = piece
                buffer_start = cursor
            cursor += len(piece)
        if buffer:
            chunks.extend(self._split(buffer, buffer_start, separators[1:]))
        return chunks

    @staticmethod
    def _split_keep_separator(text: str, sep: str) -> list[str]:
        parts = text.split(sep)
        return [p + sep if i < len(parts) - 1 else p for i, p in enumerate(parts)]

    def _hard_cut(self, text: str, offset: int) -> list[Chunk]:
        approx_chars = max(self._max_words * 6, 1)
        chunks = []
        i = 0
        while i < len(text):
            piece = text[i : i + approx_chars]
            chunks.append(Chunk(text=piece, start=offset + i, end=offset + i + len(piece)))
            i += approx_chars
        return chunks
