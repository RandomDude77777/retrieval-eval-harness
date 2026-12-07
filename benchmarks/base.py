from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Query:

    question: str
    relevant_ids: set[str]
    query_id: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkInfo:

    name: str
    description: str
    url: str
    data_license: str
    commercial_use: bool
    has_retrieval_ground_truth: bool
    verified: bool
    notes: str = ""


class Benchmark(ABC):

    info: BenchmarkInfo

    @abstractmethod
    def load(self, limit: int | None = None) -> tuple[dict[str, str], list[Query]]:
        pass

    def require_retrieval_ground_truth(self) -> None:
        if not self.info.has_retrieval_ground_truth:
            raise ValueError(
                f"{self.info.name} has no retrieval-level ground truth — it can "
                "score generation, not retrieval. Using it here would produce a "
                "number that never inspected a passage."
            )
