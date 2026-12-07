import re

from retrieval_backend.base import Retriever, RetrievedChunk

_BOILERPLATE_MARKERS = re.compile(
    r"\bTHIS\s+[A-Z][A-Z\s]+AGREEMENT\b"
    r"|\bWHEREAS\b"
    r"|\bNOW,?\s+THEREFORE\b"
    r"|\bWITNESSETH\b"
    r"|\bis\s+(?:made|entered into)\s+(?:as of|by and between|between)\b",
    re.IGNORECASE,
)


def is_boilerplate(text: str) -> bool:
    return bool(_BOILERPLATE_MARKERS.search(text[:400]))


class GroundingFilteredRetriever(Retriever):
    def __init__(self, base_retriever: Retriever, candidate_depth: int = 10):
        self._base = base_retriever
        self._candidate_depth = candidate_depth
        self._corpus: dict[str, str] = {}

    def index(self, chunks: dict[str, str]) -> None:
        self._base.index(chunks)
        self._corpus = chunks

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        candidates = self._base.retrieve(query, self._candidate_depth)
        non_boilerplate = [c for c in candidates if not is_boilerplate(self._corpus[c.chunk_id])]
        boilerplate = [c for c in candidates if is_boilerplate(self._corpus[c.chunk_id])]
        reordered = non_boilerplate + boilerplate
        return reordered[:k]
