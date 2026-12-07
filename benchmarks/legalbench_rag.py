from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

PROVENANCE = "legalbench-rag (third-party, LLM-assisted construction)"


@dataclass(frozen=True)
class LegalBenchQuery:

    query: str
    spans: tuple[tuple[str, int, int], ...]
    tags: tuple[str, ...] = ()
    provenance: str = PROVENANCE

    @property
    def source_doc_ids(self) -> set[str]:
        return {doc_id for doc_id, _, _ in self.spans}

    @property
    def is_multi_document(self) -> bool:
        return len(self.source_doc_ids) > 1


def _doc_id(file_path: str) -> str:
    return Path(file_path).stem


def load_benchmark(
    path: Path | str, dataset_filter: str | None = "cuad"
) -> list[LegalBenchQuery]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tests = data.get("tests") if isinstance(data, dict) else data
    if not isinstance(tests, list):
        raise ValueError(
            f"{path}: expected a list of test cases, or an object with a 'tests' "
            f"list; got {type(tests).__name__}. Check the download is the benchmark "
            f"JSON and not the corpus."
        )

    out: list[LegalBenchQuery] = []
    for record in tests:
        snippets = record.get("snippets") or []
        spans: list[tuple[str, int, int]] = []
        for snippet in snippets:
            file_path = snippet["file_path"]
            if dataset_filter and dataset_filter not in file_path.lower():
                continue
            start, end = snippet["span"]
            spans.append((_doc_id(file_path), int(start), int(end)))
        if not spans:
            continue
        out.append(
            LegalBenchQuery(
                query=record["query"],
                spans=tuple(spans),
                tags=tuple(record.get("tags", ())),
            )
        )
    return out


def load_corpus(corpus_dir: Path | str) -> dict[str, str]:
    root = Path(corpus_dir)
    documents: dict[str, str] = {}
    collisions: list[str] = []
    for txt in sorted(root.rglob("*.txt")):
        doc_id = txt.stem
        if doc_id in documents:
            collisions.append(doc_id)
            continue
        documents[doc_id] = txt.read_text(encoding="utf-8", errors="replace")
    if collisions:
        raise ValueError(
            f"{len(collisions)} duplicate document stems in {root} "
            f"(e.g. {collisions[:3]}). Filenames are the join key against gold "
            f"spans, so a collision would attach a label to the wrong contract."
        )
    return documents


def to_questions_records(queries: list[LegalBenchQuery]) -> list[dict]:
    records = []
    for q in queries:
        for doc_id, start, end in q.spans:
            records.append(
                {
                    "question": q.query,
                    "source_doc_id": doc_id,
                    "gold_span": [start, end],
                    "provenance": q.provenance,
                    "tags": list(q.tags),
                }
            )
    return records
