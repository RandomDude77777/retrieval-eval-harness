from __future__ import annotations

import json
import random
import re
import sys
from datetime import date
from pathlib import Path

from chunking.base import Chunker
from chunking.density_snap import DensitySnapChunker
from chunking.fixed_size import FixedSizeChunker
from chunking.recursive import RecursiveChunker
from chunking.structure_aware import StructureAwareChunker
from corpora.ugly.cuad.loader import (
    chunk_corpus,
    load_cuad_documents,
    resolve_gold_span_to_chunk_ids,
)
from retrieval_backend.lexical import LexicalRetriever

K = 5
SEED = 20260728

_STOP = set(
    "the a an of to in for and or by on at as is are was were be been it its this that "
    "with from any each all shall will may must not no such other under over into".split()
)
_SENT = re.compile(r"(?<=[.;])\s+(?=[A-Z\"(])")


def build_configs() -> dict[str, Chunker]:
    return {
        "fixed_200_20": FixedSizeChunker(200, 20),
        "fixed_300_75": FixedSizeChunker(300, 75),
        "fixed_500_100": FixedSizeChunker(500, 100),
        "recursive_150": RecursiveChunker(150),
        "recursive_300": RecursiveChunker(300),
        "structure_aware": StructureAwareChunker(),
        "snap_300": DensitySnapChunker(window_words=300),
        "snap_500": DensitySnapChunker(window_words=500),
    }


def sample_pseudo_queries(
    docs: dict[str, str], n: int, rng: random.Random
) -> list[tuple[str, int, int]]:
    doc_ids = list(docs)
    out: list[tuple[str, int, int]] = []
    guard = 0
    while len(out) < n and guard < n * 60:
        guard += 1
        did = rng.choice(doc_ids)
        text = docs[did]
        if len(text) < 2000:
            continue
        pos = rng.randrange(0, len(text) - 1500)
        window = text[pos : pos + 1500]
        parts = _SENT.split(window)
        offset = pos
        candidates = []
        for p in parts:
            s, e = offset, offset + len(p)
            offset = e + 1
            if 15 <= len(p.split()) <= 45 and sum(c.isalpha() for c in p) > 60:
                candidates.append((s, e))
        if candidates:
            s, e = rng.choice(candidates)
            out.append((did, s, e))
    return out


def make_query(span_text: str, overlap: float, rng: random.Random) -> str:
    if overlap >= 1.0:
        return span_text.strip()
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z\-']+", span_text) if w.lower() not in _STOP]
    if not words:
        return span_text.strip()
    keep = max(3, int(round(len(words) * overlap)))
    idx = sorted(rng.sample(range(len(words)), min(keep, len(words))))
    return " ".join(words[i] for i in idx)


def score_config(
    name: str,
    chunker: Chunker,
    docs: dict[str, str],
    query_sets: dict[str, list[tuple[str, str, int, int]]],
) -> dict[str, float]:
    corpus, chunk_index = chunk_corpus(docs, chunker)
    retriever = LexicalRetriever()
    retriever.index(corpus)

    results: dict[str, float] = {}
    for set_name, queries in query_sets.items():
        hits = 0
        used = 0
        for question, did, s, e in queries:
            gold = set(resolve_gold_span_to_chunk_ids(chunk_index, did, s, e))
            if not gold:
                continue
            used += 1
            got = {c.chunk_id for c in retriever.retrieve(question, K)}
            hits += bool(gold & got)
        results[set_name] = hits / used if used else 0.0
    results["n_chunks"] = float(len(corpus))
    return results


def kendall_tau(a: list[str], b: list[str]) -> float:
    rank_b = {name: i for i, name in enumerate(b)}
    items = [rank_b[name] for name in a]
    n = len(items)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            if items[i] < items[j]:
                conc += 1
            elif items[i] > items[j]:
                disc += 1
    total = conc + disc
    return (conc - disc) / total if total else 0.0


def main() -> None:
    n_synth = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = random.Random(SEED)

    docs = load_cuad_documents()
    print(f"corpus: {len(docs)} documents")

    human = [json.loads(l) for l in open("corpora/ugly/cuad/questions.jsonl")]
    human_queries = [(q["question"], q["source_doc_id"], *q["gold_span"]) for q in human]
    print(f"human labels: {len(human_queries)}")

    spans = sample_pseudo_queries(docs, n_synth, rng)
    print(f"pseudo-query spans sampled: {len(spans)}")

    query_sets: dict[str, list[tuple[str, str, int, int]]] = {"human": human_queries}
    for label, overlap in (("synth_verbatim", 1.0), ("synth_60pct", 0.6), ("synth_30pct", 0.3)):
        query_sets[label] = [
            (make_query(docs[d][s:e], overlap, rng), d, s, e) for d, s, e in spans
        ]

    configs = build_configs()
    scores: dict[str, dict[str, float]] = {}
    for name, chunker in configs.items():
        scores[name] = score_config(name, chunker, docs, query_sets)
        row = scores[name]
        print(
            f"  {name:16s} chunks={int(row['n_chunks']):6d}  "
            + "  ".join(f"{k}={row[k]:.3f}" for k in query_sets)
        )

    order = {
        s: [n for n, _ in sorted(scores.items(), key=lambda kv: -kv[1][s])]
        for s in query_sets
    }

    print("\n=== rankings (best first) ===")
    for s, names in order.items():
        print(f"{s:16s} {' > '.join(names)}")

    print("\n=== Kendall tau vs human ranking ===")
    taus = {}
    for s in query_sets:
        if s == "human":
            continue
        taus[s] = kendall_tau(order["human"], order[s])
        print(f"{s:16s} tau = {taus[s]:+.3f}")

    out_dir = Path("results") / f"{date.today().isoformat()}_cuad_rank_correlation"
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "n_documents": len(docs),
                "n_human_queries": len(human_queries),
                "n_synthetic_queries": len(spans),
                "k": K,
                "retriever": "bm25",
                "scores": scores,
                "rankings": order,
                "kendall_tau_vs_human": taus,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {out_dir}/summary.json")


if __name__ == "__main__":
    main()
