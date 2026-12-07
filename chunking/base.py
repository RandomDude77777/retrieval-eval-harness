from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    start: int
    end: int


class Chunker(ABC):
    @abstractmethod
    def chunk(self, text: str) -> list[Chunk]:
        pass


DEFAULT_OVERLAP_THRESHOLD = 0.5


def overlap_fraction(chunk: Chunk, gold_start: int, gold_end: int) -> float:
    """|[chunk.start, chunk.end) ∩ [gold_start, gold_end)| / (gold_end - gold_start),
    in [0, 1]. 0.0 if gold_end <= gold_start.
    """
    if gold_end <= gold_start:
        return 0.0
    lo = max(chunk.start, gold_start)
    hi = min(chunk.end, gold_end)
    return max(0, hi - lo) / (gold_end - gold_start)


def covers_span(
    chunk: Chunk,
    gold_start: int,
    gold_end: int,
    threshold: float = DEFAULT_OVERLAP_THRESHOLD,
) -> bool:
    return overlap_fraction(chunk, gold_start, gold_end) >= threshold


def word_offsets(text: str) -> list[tuple[int, int]]:
    offsets = []
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        while i < n and not text[i].isspace():
            i += 1
        offsets.append((start, i))
    return offsets
