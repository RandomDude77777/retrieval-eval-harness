import re

import numpy as np
from sentence_transformers import SentenceTransformer

from chunking.base import Chunk, Chunker

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class SemanticChunker(Chunker):
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        breakpoint_percentile: float = 90.0,
    ):
        self._model = SentenceTransformer(model_name)
        self._breakpoint_percentile = breakpoint_percentile
        self.embedding_calls = 0

    def chunk(self, text: str) -> list[Chunk]:
        sentences = self._split_sentences(text)
        if len(sentences) <= 1:
            return [Chunk(text=text, start=0, end=len(text))] if text.strip() else []

        sentence_texts = [s[0] for s in sentences]
        embeddings = self._model.encode(
            sentence_texts, normalize_embeddings=True, convert_to_numpy=True
        )
        self.embedding_calls += len(sentence_texts)

        distances = 1.0 - np.sum(embeddings[:-1] * embeddings[1:], axis=1)
        threshold = np.percentile(distances, self._breakpoint_percentile)
        breakpoints = {i for i, d in enumerate(distances) if d >= threshold}

        chunks = []
        group_start_idx = 0
        for i in range(len(sentences)):
            if i in breakpoints or i == len(sentences) - 1:
                start = sentences[group_start_idx][1]
                end = sentences[i][2]
                chunks.append(Chunk(text=text[start:end], start=start, end=end))
                group_start_idx = i + 1
        return chunks

    @staticmethod
    def _split_sentences(text: str) -> list[tuple[str, int, int]]:
        sentences = []
        cursor = 0
        for match in _SENTENCE_SPLIT_RE.finditer(text):
            end = match.start()
            if text[cursor:end].strip():
                sentences.append((text[cursor:end], cursor, end))
            cursor = match.end()
        if cursor < len(text) and text[cursor:].strip():
            sentences.append((text[cursor:], cursor, len(text)))
        return sentences
