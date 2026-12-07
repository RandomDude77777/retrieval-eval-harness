from __future__ import annotations

import csv
import json
from pathlib import Path

from benchmarks.base import Benchmark, BenchmarkInfo, Query
from benchmarks.registry import BEIR


class BeirFormatBenchmark(Benchmark):
    def __init__(
        self,
        root: str | Path,
        split: str = "test",
        min_score: int = 1,
        info: BenchmarkInfo | None = None,
    ):
        self.root = Path(root)
        self.split = split
        self.min_score = min_score
        self.info = info or BEIR

    def load(self, limit: int | None = None) -> tuple[dict[str, str], list[Query]]:
        self.require_retrieval_ground_truth()

        corpus = self._load_corpus()
        query_text = self._load_queries()
        qrels = self._load_qrels()

        queries: list[Query] = []
        for qid, relevant in qrels.items():
            if qid not in query_text:
                continue
            present = {pid for pid in relevant if pid in corpus}
            if not present:
                continue
            queries.append(
                Query(question=query_text[qid], relevant_ids=present, query_id=qid)
            )
            if limit is not None and len(queries) >= limit:
                break

        if not queries:
            raise ValueError(
                f"no usable queries in {self.root} — check that qrels/{self.split}.tsv "
                "references ids present in corpus.jsonl and queries.jsonl"
            )
        return corpus, queries

    def _load_corpus(self) -> dict[str, str]:
        path = self.root / "corpus.jsonl"
        corpus: dict[str, str] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                title = (row.get("title") or "").strip()
                text = (row.get("text") or "").strip()
                corpus[row["_id"]] = f"{title}\n\n{text}".strip() if title else text
        return corpus

    def _load_queries(self) -> dict[str, str]:
        path = self.root / "queries.jsonl"
        out: dict[str, str] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                out[row["_id"]] = row["text"]
        return out

    def _load_qrels(self) -> dict[str, set[str]]:
        path = self.root / "qrels" / f"{self.split}.tsv"
        rels: dict[str, set[str]] = {}
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.reader(f, delimiter="\t")
            header = next(reader, None)
            if header and header[0].strip().lower() not in {"query-id", "qid"}:
                f.seek(0)
                reader = csv.reader(f, delimiter="\t")
            for row in reader:
                if len(row) < 3:
                    continue
                qid, pid, score = row[0], row[1], row[2]
                try:
                    if int(score) < self.min_score:
                        continue
                except ValueError:
                    continue
                rels.setdefault(qid, set()).add(pid)
        return rels
