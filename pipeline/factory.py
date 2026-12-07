from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from chunking.base import Chunk
from pipeline import registry
from pipeline.stages import NONE, BuiltIndex, Pipeline, PipelineConfig, Stage

Chunked = tuple[dict[str, str], dict[str, tuple[str, Chunk]]]


class PipelineFactory:

    def __init__(
        self,
        documents: dict[str, str],
        log: Callable[[str], None] = print,
        build: Callable[[Stage, str], Any] = registry.build,
    ) -> None:
        self.documents = documents
        self._log = log
        self._build = build
        self._chunked: dict[str, Chunked] = {}
        self._indexes: dict[tuple[str, str], tuple[dict[str, str], dict[str, tuple[str, ...]]]] = {}
        self._retrievers: dict[tuple, Any] = {}
        self._components: dict[tuple[Stage, str], Any] = {}
        self.stats = {
            "chunkings": 0,
            "augments": 0,
            "retriever_builds": 0,
            "hybrid_reused_index": 0,
        }


    def chunked(self, chunk: str) -> Chunked:
        if chunk not in self._chunked:
            from corpora.ugly.cuad.loader import chunk_corpus

            chunker = self._build(Stage.CHUNK, chunk)
            t0 = time.perf_counter()
            self._chunked[chunk] = chunk_corpus(self.documents, chunker)
            self.stats["chunkings"] += 1
            self._log(
                f"  [chunk] {chunk}: {len(self._chunked[chunk][0]):,} chunks "
                f"({time.perf_counter() - t0:.1f}s)"
            )
        return self._chunked[chunk]

    def index_texts(
        self, config: PipelineConfig
    ) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
        signature = config.index_signature()
        if signature not in self._indexes:
            corpus, _ = self.chunked(config.chunk)
            if config.index_augment == NONE:
                self._indexes[signature] = (corpus, {})
            else:
                augment = self._build(Stage.INDEX_AUGMENT, config.index_augment)
                bind = getattr(augment, "bind_documents", None)
                if callable(bind):
                    bind(self.documents)
                t0 = time.perf_counter()
                texts = augment.augment(dict(corpus))
                attribution = dict(getattr(augment, "attribution", None) or {})
                self._indexes[signature] = (texts, attribution)
                self.stats["augments"] += 1
                self._log(
                    f"  [augment] {config.chunk} + {config.index_augment}: "
                    f"{len(texts):,} entries, {len(attribution):,} attributed "
                    f"({time.perf_counter() - t0:.1f}s)"
                )
        return self._indexes[signature]

    def _primitive(self, signature: tuple[str, str], name: str, texts: dict[str, str]) -> Any:
        key = (signature, name)
        if key not in self._retrievers:
            retriever = self._build(Stage.RETRIEVE, name)
            t0 = time.perf_counter()
            retriever.index(texts)
            self._retrievers[key] = retriever
            self.stats["retriever_builds"] += 1
            self._log(
                f"  [build] {signature[0]} + {name}: {time.perf_counter() - t0:.1f}s"
            )
        return self._retrievers[key]

    def retriever(self, config: PipelineConfig) -> Any:
        signature = config.index_signature()
        texts, _ = self.index_texts(config)
        if config.retrieve != "hybrid":
            return self._primitive(signature, config.retrieve, texts)

        from retrieval_backend.hybrid import _CANDIDATE_DEPTH, HybridRetriever

        depth = max(_CANDIDATE_DEPTH, config.candidate_depth)
        key = (signature, "hybrid", depth)
        if key not in self._retrievers:
            self._retrievers[key] = HybridRetriever.from_indexed(
                dense=self._primitive(signature, "dense", texts),
                lexical=self._primitive(signature, "lexical", texts),
                corpus_size=len(texts),
                candidate_depth=depth,
            )
            self.stats["hybrid_reused_index"] += 1
        return self._retrievers[key]


    def component(self, stage: Stage, name: str) -> Any:
        if name == NONE:
            return None
        key = (stage, name)
        if key not in self._components:
            self._components[key] = self._build(stage, name)
        return self._components[key]

    def pipeline(self, config: PipelineConfig) -> Pipeline:
        texts, attribution = self.index_texts(config)
        index = BuiltIndex(
            signature=config.index_signature(),
            texts=texts,
            retriever_name=config.retrieve,
            retriever=self.retriever(config),
            attribution=attribution,
            augmented_with=config.index_augment,
        )
        return Pipeline(
            config=config,
            index=index,
            query_transform=self.component(Stage.QUERY_TRANSFORM, config.query_transform),
            reranker=self.component(Stage.RERANK, config.rerank),
            verifier=self.component(Stage.VERIFY, config.verify),
        )
