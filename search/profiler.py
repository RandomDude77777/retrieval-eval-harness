from __future__ import annotations

import math
import re
from collections import Counter

from chunking.base import Chunker
from search.agent import CorpusProfile

_WORD = re.compile(r"[a-z][a-z'-]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def term_saturation(documents: dict[str, str], sample: int = 200) -> float:
    """Over the first `sample` documents (N of them), with df(t) the number of
    documents containing term t and V the vocabulary:

        |{t ∈ V : df(t) > N/2}| / |V|

    0.0 if there are no documents or no terms.
    """
    docs = list(documents.values())[:sample]
    if not docs:
        return 0.0
    doc_frequency: Counter[str] = Counter()
    for text in docs:
        doc_frequency.update(set(_tokens(text)))
    if not doc_frequency:
        return 0.0
    half = len(docs) / 2
    common = sum(1 for count in doc_frequency.values() if count > half)
    return common / len(doc_frequency)


def phrasing_divergence(documents: dict[str, str], sample: int = 100) -> float:
    """Mean pairwise Jaccard distance over the vocabularies V_i of the first
    `sample` non-empty documents:

        mean_{i<j} (1 - |V_i ∩ V_j| / |V_i ∪ V_j|)

    0.0 if fewer than two documents remain.
    """
    vocabularies = [set(_tokens(text)) for text in list(documents.values())[:sample]]
    vocabularies = [v for v in vocabularies if v]
    if len(vocabularies) < 2:
        return 0.0

    total, pairs = 0.0, 0
    for i in range(len(vocabularies)):
        for j in range(i + 1, len(vocabularies)):
            a, b = vocabularies[i], vocabularies[j]
            union = len(a | b)
            if not union:
                continue
            total += 1.0 - len(a & b) / union
            pairs += 1
    return total / pairs if pairs else 0.0


def profile_corpus(
    name: str,
    documents: dict[str, str],
    chunker: Chunker,
    labelled_doc_ids: list[str] | None = None,
    n_labels: int = 0,
    measure_divergence: bool = True,
) -> CorpusProfile:
    chunks_per_doc: dict[str, int] = {}
    total_chunks = 0
    for doc_id, text in documents.items():
        count = len(chunker.chunk(text))
        chunks_per_doc[doc_id] = count
        total_chunks += count

    target_ids = labelled_doc_ids if labelled_doc_ids else list(documents)
    doc_chunk_counts = tuple(
        chunks_per_doc[doc_id] for doc_id in target_ids if doc_id in chunks_per_doc
    )

    return CorpusProfile(
        name=name,
        n_documents=len(documents),
        n_chunks=total_chunks,
        doc_chunk_counts=doc_chunk_counts,
        phrasing_divergence=phrasing_divergence(documents) if measure_divergence else None,
        n_labels=n_labels,
    )


def describe(profile: CorpusProfile, k: int = 5) -> str:
    lines = [
        f"corpus: {profile.name}",
        f"  documents          {profile.n_documents:,}",
        f"  chunks             {profile.n_chunks:,}",
        f"  labels             {profile.n_labels}",
    ]
    if profile.doc_chunk_counts:
        counts = sorted(profile.doc_chunk_counts)
        lines += [
            f"  labelled-doc size  min {counts[0]} / median "
            f"{profile.median_doc_chunks:.0f} / max {counts[-1]} chunks",
            f"  trivial at k={k}     {profile.trivial_fraction(k):.0%} of labelled "
            f"documents return essentially whole in top-{k}",
        ]
    if profile.phrasing_divergence is not None:
        lines.append(f"  phrasing divergence {profile.phrasing_divergence:.3f}")

    lines.append("")
    lines.append("reads as:")
    if profile.trivial_fraction(k) > 0.30:
        lines.append(
            "  - A blended recall@k here is a composition artifact. Stratify by "
            "document size before comparing anything."
        )
    else:
        lines.append(
            "  - Labelled documents are mostly large enough that top-k forces a "
            "real choice, so recall@k is measuring retrieval."
        )
    if profile.n_labels and profile.n_labels < 150:
        needed = _required_labels(profile.n_labels)
        lines.append(
            f"  - {profile.n_labels} labels is below the ~150 floor at which systems "
            f"become distinguishable at all; roughly {needed} would be needed to "
            f"referee a config ranking on this corpus."
        )
    if profile.phrasing_divergence is not None and profile.phrasing_divergence >= 0.25:
        lines.append(
            "  - High phrasing divergence: weak prior that HyDE underperforms, since "
            "its mechanism depends on guessing the target's wording. Logged as a "
            "prediction, not acted on."
        )
    return "\n".join(lines)


def _required_labels(current: int) -> int:
    return int(math.ceil(max(300, current * 8) / 50.0) * 50)
