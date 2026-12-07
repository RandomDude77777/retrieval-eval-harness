from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    score: float


class Retriever(ABC):

    @abstractmethod
    def index(self, chunks: dict[str, str]) -> None:
        pass

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        pass
