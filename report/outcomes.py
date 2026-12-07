from __future__ import annotations

import csv
import json
from pathlib import Path

from pipeline.stages import PipelineConfig

_COLUMNS = [
    "config",
    "label",
    "chunk",
    "index_augment",
    "query_transform",
    "retrieve",
    "rerank",
    "verify",
    "candidate_depth",
    "query_index",
    "hit",
]


def write_outcomes(
    outcome,
    directory: Path | str,
    questions: list[str] | None = None,
    meta: dict | None = None,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "outcomes.csv"
    if path.exists():
        raise FileExistsError(f"{path} already exists; runs never overwrite (docs/PROTOCOL.md)")

    order = outcome.query_order
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(_COLUMNS)
        for config in sorted(outcome.outcomes):
            for position, hit in enumerate(outcome.outcomes[config]):
                writer.writerow(
                    [
                        config.fingerprint(),
                        config.label,
                        config.chunk,
                        config.index_augment,
                        config.query_transform,
                        config.retrieve,
                        config.rerank,
                        config.verify,
                        config.candidate_depth,
                        order[position] if position < len(order) else position,
                        int(bool(hit)),
                    ]
                )

    if questions is not None:
        with open(directory / "questions.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["query_index", "question"])
            for index, question in enumerate(questions):
                writer.writerow([index, question])

    if meta is not None:
        (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return path


def read_outcomes(path: Path | str) -> dict[PipelineConfig, dict[int, bool]]:
    matrix: dict[PipelineConfig, dict[int, bool]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            config = PipelineConfig(
                chunk=row["chunk"],
                index_augment=row["index_augment"],
                query_transform=row["query_transform"],
                retrieve=row["retrieve"],
                rerank=row["rerank"],
                verify=row["verify"],
                candidate_depth=int(row["candidate_depth"]),
            )
            matrix.setdefault(config, {})[int(row["query_index"])] = row["hit"] == "1"
    return matrix
