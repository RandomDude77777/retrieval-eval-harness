from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Protocol, runtime_checkable

from retrieval_backend.base import RetrievedChunk

NONE = "none"


class Stage(str, Enum):

    CHUNK = "chunk"
    INDEX_AUGMENT = "index_augment"
    QUERY_TRANSFORM = "query_transform"
    RETRIEVE = "retrieve"
    RERANK = "rerank"
    VERIFY = "verify"


INDEX_TIME: frozenset[Stage] = frozenset({Stage.CHUNK, Stage.INDEX_AUGMENT})

REQUIRED: frozenset[Stage] = frozenset({Stage.CHUNK, Stage.RETRIEVE})

SHADOWABLE: frozenset[Stage] = frozenset(Stage) - REQUIRED


@runtime_checkable
class QueryTransform(Protocol):

    def transform(self, query: str) -> str | list[str]: ...


@runtime_checkable
class IndexAugment(Protocol):

    def augment(self, chunks: dict[str, str]) -> dict[str, str]: ...


@runtime_checkable
class Reranker(Protocol):

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], texts: dict[str, str], k: int
    ) -> list[RetrievedChunk]: ...


@runtime_checkable
class Verifier(Protocol):

    def verify(
        self, query: str, results: list[RetrievedChunk], texts: dict[str, str]
    ) -> list[RetrievedChunk]: ...


@dataclass(frozen=True, order=True)
class PipelineConfig:

    chunk: str
    retrieve: str
    query_transform: str = NONE
    index_augment: str = NONE
    rerank: str = NONE
    verify: str = NONE
    candidate_depth: int = 50

    def components(self) -> dict[Stage, str]:
        return {
            Stage.CHUNK: self.chunk,
            Stage.INDEX_AUGMENT: self.index_augment,
            Stage.QUERY_TRANSFORM: self.query_transform,
            Stage.RETRIEVE: self.retrieve,
            Stage.RERANK: self.rerank,
            Stage.VERIFY: self.verify,
        }

    def component_at(self, stage: Stage) -> str:
        return self.components()[stage]

    def active(self) -> dict[Stage, str]:
        return {s: c for s, c in self.components().items() if c != NONE}

    def with_component(self, stage: Stage, component: str) -> PipelineConfig:
        return replace(self, **{stage.value: component})

    def component_signature(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted((s.value, c) for s, c in self.components().items()))

    def index_signature(self) -> tuple[str, str]:
        return (self.chunk, self.index_augment)

    def fingerprint(self) -> str:
        parts = [f"{s.value}={c}" for s, c in sorted(self.components().items())]
        parts.append(f"candidate_depth={self.candidate_depth}")
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:12]

    @property
    def label(self) -> str:
        ordered = [
            self.chunk,
            self.index_augment,
            self.query_transform,
            self.retrieve,
            self.rerank,
            self.verify,
        ]
        shown = " -> ".join(c for c in ordered if c != NONE)
        return f"{shown} (d={self.candidate_depth})"


@dataclass
class BuiltIndex:

    signature: tuple[str, str]
    texts: dict[str, str]
    retriever_name: str
    retriever: object
    attribution: dict[str, tuple[str, ...]] = field(default_factory=dict)
    augmented_with: str = NONE

    def expand(self, chunk_ids: list[str]) -> list[str]:
        if not self.attribution:
            return chunk_ids
        out: list[str] = []
        seen: set[str] = set()
        for cid in chunk_ids:
            for leaf in self.attribution.get(cid, (cid,)):
                if leaf not in seen:
                    seen.add(leaf)
                    out.append(leaf)
        return out

    def retrieved_chars(self, chunk_ids: list[str]) -> int:
        return sum(len(self.texts.get(cid, "")) for cid in self.expand(chunk_ids))


def _require_stage(stage: Stage, name: str, component: object | None) -> None:
    if (name != NONE) != (component is not None):
        supplied = "no component was" if component is None else "a component was"
        raise ValueError(
            f"config.{stage.value}={name!r} but {supplied} supplied. A stage named in "
            f"the config must actually run (and only then), or its measured effect is "
            f"silently zero"
        )


class Pipeline:

    def __init__(
        self,
        config: PipelineConfig,
        index: BuiltIndex,
        query_transform: QueryTransform | None = None,
        reranker: Reranker | None = None,
        verifier: Verifier | None = None,
    ) -> None:
        _require_stage(Stage.QUERY_TRANSFORM, config.query_transform, query_transform)
        _require_stage(Stage.RERANK, config.rerank, reranker)
        _require_stage(Stage.VERIFY, config.verify, verifier)
        if index.signature != config.index_signature():
            raise ValueError(
                f"index was built for {index.signature} but the config needs "
                f"{config.index_signature()}"
            )
        if index.augmented_with != config.index_augment:
            raise ValueError(
                f"config.index_augment={config.index_augment!r} but the index was built "
                f"with {index.augmented_with!r}; build it through pipeline/factory.py"
            )
        if index.retriever_name != config.retrieve:
            raise ValueError(
                f"index holds retriever {index.retriever_name!r} but the config names "
                f"{config.retrieve!r}"
            )
        self.config = config
        self.index = index
        self._query_transform = query_transform
        self._reranker = reranker
        self._verifier = verifier

    def run(self, query: str, k: int) -> list[RetrievedChunk]:
        queries: list[str] = [query]
        if self._query_transform is not None:
            transformed = self._query_transform.transform(query)
            queries = [transformed] if isinstance(transformed, str) else list(transformed)
            if not queries:
                queries = [query]

        depth = self.config.candidate_depth
        if len(queries) == 1:
            results = self.index.retriever.retrieve(queries[0], depth)
        else:
            from retrieval_backend.hybrid import reciprocal_rank_fusion

            rankings = [self.index.retriever.retrieve(q, depth) for q in queries]
            results = reciprocal_rank_fusion(rankings)[:depth]

        if self._reranker is not None:
            results = self._reranker.rerank(query, results, self.index.texts, k)

        if self._verifier is not None:
            results = self._verifier.verify(query, results, self.index.texts)

        top = results[:k]

        if self.index.attribution:
            expanded = self.index.expand([r.chunk_id for r in top])
            by_id = {r.chunk_id: r for r in top}
            return [
                by_id.get(cid, RetrievedChunk(chunk_id=cid, score=0.0))
                for cid in expanded
            ]

        return top
