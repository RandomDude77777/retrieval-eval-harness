from __future__ import annotations

import json
from pathlib import Path

from benchmarks.base import Benchmark, Query
from benchmarks.registry import MULTIHOP_RAG

_HF_REPO = "yixuantt/MultiHopRAG"


class MultiHopRAGBenchmark(Benchmark):
    def __init__(
        self,
        corpus_path: str | Path | None = None,
        qa_path: str | Path | None = None,
    ):
        self.info = MULTIHOP_RAG
        self.corpus_path = Path(corpus_path) if corpus_path else None
        self.qa_path = Path(qa_path) if qa_path else None
        self.title_collisions: list[str] = []


    def _rows(self) -> tuple[list[dict], list[dict]]:
        if self.corpus_path and self.qa_path:
            return (
                json.loads(self.corpus_path.read_text(encoding="utf-8")),
                json.loads(self.qa_path.read_text(encoding="utf-8")),
            )
        try:
            from datasets import load_dataset
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError(
                "loading MultiHop-RAG from HuggingFace needs the `datasets` "
                "package (declared in pyproject.toml), or pass corpus_path and "
                "qa_path to load local JSON exports instead."
            ) from exc
        corpus = list(load_dataset(_HF_REPO, "corpus", split="train"))
        qa = list(load_dataset(_HF_REPO, "MultiHopRAG", split="train"))
        return corpus, qa


    def load(self, limit: int | None = None) -> tuple[dict[str, str], list[Query]]:
        self.require_retrieval_ground_truth()
        corpus_rows, qa_rows = self._rows()

        corpus: dict[str, str] = {}
        seen: set[str] = set()
        for row in corpus_rows:
            title = (row.get("title") or "").strip()
            if not title:
                continue
            body = (row.get("body") or row.get("text") or "").strip()
            if title in seen:
                self.title_collisions.append(title)
                continue
            seen.add(title)
            corpus[title] = f"{title}\n\n{body}".strip()

        queries: list[Query] = []
        for i, row in enumerate(qa_rows):
            question = (row.get("query") or "").strip()
            if not question:
                continue
            relevant = {
                (ev.get("title") or "").strip()
                for ev in (row.get("evidence_list") or [])
                if (ev.get("title") or "").strip() in corpus
            }
            if not relevant:
                continue
            queries.append(
                Query(
                    question=question,
                    relevant_ids=relevant,
                    query_id=str(i),
                    metadata={
                        "question_type": row.get("question_type", ""),
                        "answer": row.get("answer", ""),
                        "n_evidence": len(relevant),
                    },
                )
            )
            if limit is not None and len(queries) >= limit:
                break

        if not queries:
            raise ValueError("no queries resolved to corpus documents by title")
        return corpus, queries
