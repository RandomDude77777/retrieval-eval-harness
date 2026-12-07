import csv
import sys
import time
from datetime import date
from pathlib import Path

from chunking.density_snap import DensitySnapChunker
from chunking.fixed_size import FixedSizeChunker
from chunking.recursive import RecursiveChunker
from chunking.semantic import SemanticChunker
from chunking.structure_aware import StructureAwareChunker

_FIELDNAMES = [
    "method",
    "num_docs",
    "total_chunks",
    "mean_chunks_per_doc",
    "mean_chunk_words",
    "min_chunk_words",
    "max_chunk_words",
    "median_chunk_words",
    "total_latency_ms",
    "embedding_calls",
]


def load_documents(documents_dir: Path, limit: int | None = None) -> dict[str, str]:
    paths = sorted(documents_dir.glob("*.txt"))
    if limit is not None:
        paths = paths[:limit]
    return {p.stem: p.read_text(encoding="utf-8") for p in paths}


def run_comparison(
    documents: dict[str, str],
    corpus_name: str,
    results_root: Path = Path("results"),
) -> Path:
    chunkers = {
        "fixed_size": FixedSizeChunker(),
        "recursive": RecursiveChunker(),
        "structure_aware": StructureAwareChunker(),
        "semantic": SemanticChunker(),
        "density_snap": DensitySnapChunker(),
    }

    run_dir = results_root / f"{date.today().isoformat()}_{corpus_name}_chunking"
    run_dir.mkdir(parents=True, exist_ok=False)
    csv_path = run_dir / "chunking_stats.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDNAMES)
        writer.writeheader()

        for name, chunker in chunkers.items():
            sizes: list[int] = []
            total_chunks = 0

            start = time.perf_counter()
            for text in documents.values():
                chunks = chunker.chunk(text)
                total_chunks += len(chunks)
                sizes.extend(len(c.text.split()) for c in chunks)
            latency_ms = (time.perf_counter() - start) * 1000

            n = len(sizes)
            sorted_sizes = sorted(sizes)
            row = {
                "method": name,
                "num_docs": len(documents),
                "total_chunks": total_chunks,
                "mean_chunks_per_doc": round(total_chunks / len(documents), 2) if documents else 0,
                "mean_chunk_words": round(sum(sizes) / n, 1) if n else 0,
                "min_chunk_words": min(sizes) if sizes else 0,
                "max_chunk_words": max(sizes) if sizes else 0,
                "median_chunk_words": sorted_sizes[n // 2] if n else 0,
                "total_latency_ms": round(latency_ms, 2),
                "embedding_calls": getattr(chunker, "embedding_calls", 0),
            }
            writer.writerow(row)
            print(
                f"{name}: {total_chunks} chunks over {len(documents)} docs, "
                f"{latency_ms:.0f}ms, {row['embedding_calls']} embedding calls"
            )

    return csv_path


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    docs = load_documents(Path("corpora/ugly/cuad/documents"), limit=limit)
    print(f"Loaded {len(docs)} CUAD documents (limit={limit})")
    path = run_comparison(docs, corpus_name="cuad")
    print(f"Wrote {path}")
