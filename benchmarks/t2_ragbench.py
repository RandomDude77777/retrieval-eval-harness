from __future__ import annotations

import json
from pathlib import Path

from benchmarks.base import Benchmark, Query
from benchmarks.registry import T2_RAGBENCH

_HF_REPO = "G4KMU/t2-ragbench"
CONFIGS = ("FinQA", "ConvFinQA", "TAT-DQA")

_CONFIG_ALIASES = {
    "finqa": "FinQA",
    "convfinqa": "ConvFinQA",
    "tatdqa": "TAT-DQA",
    "tat-dqa": "TAT-DQA",
}


def resolve_config(name: str) -> str:
    if name in CONFIGS:
        return name
    resolved = _CONFIG_ALIASES.get(name.lower().replace("_", "-"))
    if resolved is None:
        raise ValueError(
            f"unknown T2-RAGBench config {name!r}; valid: {list(CONFIGS)}"
        )
    return resolved


class T2RAGBenchBenchmark(Benchmark):
    def __init__(
        self,
        config: str = "finqa",
        local_path: str | Path | None = None,
        include_tables: bool = True,
    ):
        self.info = T2_RAGBENCH
        self.config = resolve_config(config)
        self.local_path = Path(local_path) if local_path else None
        self.include_tables = include_tables

    def _rows(self) -> list[dict]:
        if self.local_path:
            return json.loads(self.local_path.read_text(encoding="utf-8"))
        try:
            from datasets import load_dataset
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError(
                "loading T2-RAGBench from HuggingFace needs the `datasets` "
                "package (declared in pyproject.toml), or pass local_path to "
                "load a JSON export instead."
            ) from exc
        return list(load_dataset(_HF_REPO, self.config, split="train"))

    @staticmethod
    def _passage(row: dict, include_tables: bool) -> str:
        parts = [
            (row.get("pre_text") or "").strip(),
            (row.get("table") or "").strip() if include_tables else "",
            (row.get("post_text") or "").strip(),
        ]
        body = "\n\n".join(p for p in parts if p)
        return body or (row.get("context") or "").strip()

    def load(self, limit: int | None = None) -> tuple[dict[str, str], list[Query]]:
        self.require_retrieval_ground_truth()
        rows = self._rows()

        corpus: dict[str, str] = {}
        queries: list[Query] = []
        for row in rows:
            context_id = str(row.get("context_id") or "").strip()
            question = (row.get("question") or "").strip()
            if not context_id or not question:
                continue

            if context_id not in corpus:
                passage = self._passage(row, self.include_tables)
                if not passage:
                    continue
                corpus[context_id] = passage

            queries.append(
                Query(
                    question=question,
                    relevant_ids={context_id},
                    query_id=str(row.get("id") or len(queries)),
                    metadata={
                        "answer": row.get("program_answer", ""),
                        "company": row.get("company_name", ""),
                        "year": row.get("report_year", ""),
                        "config": self.config,
                    },
                )
            )
            if limit is not None and len(queries) >= limit:
                break

        if not queries:
            raise ValueError(f"no usable rows in T2-RAGBench config {self.config!r}")
        return corpus, queries
