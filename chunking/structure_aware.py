import re

from chunking.base import Chunk, Chunker

_CLAUSE_BOUNDARY_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+|Section\s+\d+|ARTICLE\s+[IVXLCDM]+|\([a-z]\)\s+)",
    re.MULTILINE | re.IGNORECASE,
)


class StructureAwareChunker(Chunker):
    def chunk(self, text: str) -> list[Chunk]:
        boundaries = sorted({m.start() for m in _CLAUSE_BOUNDARY_RE.finditer(text)})
        if not boundaries or boundaries[0] != 0:
            boundaries = [0] + boundaries
        boundaries = boundaries + [len(text)]

        chunks = []
        for start, end in zip(boundaries, boundaries[1:]):
            piece = text[start:end]
            if piece.strip():
                chunks.append(Chunk(text=piece, start=start, end=end))
        return chunks
