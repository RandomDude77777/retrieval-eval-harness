from __future__ import annotations

import os

import numpy as np

_MODEL = "claude-haiku-4-5"
_EMBED_MODEL = "BAAI/bge-small-en-v1.5"

_SUMMARY_PROMPT = """Below are several passages from the same commercial contract \
collection. Write a single paragraph, at most 120 words, capturing what they \
collectively cover — the obligations, parties, and subject matter a reader would \
search for.

Write it as searchable prose, not as a list. Do not add a preamble.

{passages}"""


def kmeans(
    vectors: np.ndarray, n_clusters: int, seed: int = 0, iterations: int = 25
) -> np.ndarray:
    """Lloyd's k-means with k-means++ seeding, deterministic given `seed`.
    k = max(1, min(n_clusters, n)). Each new seed is drawn with probability
    proportional to its squared distance to the nearest existing seed. Then
    alternate nearest-centre assignment and centroid update for at most
    `iterations` rounds, stopping when assignments do not change. Returns one
    label in [0, k) per row.
    """
    n = len(vectors)
    n_clusters = max(1, min(n_clusters, n))
    rng = np.random.default_rng(seed)

    centres = [vectors[rng.integers(n)]]
    for _ in range(1, n_clusters):
        d2 = np.min(
            ((vectors[:, None, :] - np.array(centres)[None, :, :]) ** 2).sum(-1), axis=1
        )
        total = d2.sum()
        if total <= 0:
            centres.append(vectors[rng.integers(n)])
            continue
        centres.append(vectors[rng.choice(n, p=d2 / total)])
    centre_array = np.array(centres)

    labels = np.zeros(n, dtype=int)
    for _ in range(iterations):
        distances = ((vectors[:, None, :] - centre_array[None, :, :]) ** 2).sum(-1)
        new_labels = distances.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(n_clusters):
            members = vectors[labels == c]
            if len(members):
                centre_array[c] = members.mean(axis=0)
    return labels


class RaptorAugment:

    ID_PREFIX = "raptor"

    def __init__(
        self,
        levels: int = 1,
        max_cluster_size: int = 8,
        seed: int = 0,
        model: str = _MODEL,
        embed_model: str = _EMBED_MODEL,
    ) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set — RaptorAugment summarises every cluster "
                "with a billed API call and will not run without an explicit key."
            )
        import anthropic
        from sentence_transformers import SentenceTransformer

        self._client = anthropic.Anthropic(api_key=api_key)
        self._embedder = SentenceTransformer(embed_model)
        self._model = model
        self._levels = levels
        self._max_cluster_size = max_cluster_size
        self._seed = seed
        self.attribution: dict[str, tuple[str, ...]] = {}
        self.api_calls = 0
        self.failures = 0

    @property
    def expected_fanout(self) -> float:
        if not self.attribution:
            return 1.0
        total = sum(len(v) for v in self.attribution.values())
        return total / len(self.attribution)

    def _summarise(self, texts: list[str]) -> str:
        passages = "\n\n---\n\n".join(t[:1200] for t in texts)
        message = self._client.messages.create(
            model=self._model,
            max_tokens=250,
            messages=[
                {"role": "user", "content": _SUMMARY_PROMPT.format(passages=passages)}
            ],
        )
        self.api_calls += 1
        return "".join(
            b.text for b in message.content if getattr(b, "type", None) == "text"
        ).strip()

    def augment(self, chunks: dict[str, str]) -> dict[str, str]:
        out = dict(chunks)
        self.attribution = {}

        current_ids = list(chunks.keys())
        for level in range(self._levels):
            if len(current_ids) <= self._max_cluster_size:
                break

            vectors = self._embedder.encode(
                [out[cid] for cid in current_ids],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            n_clusters = max(2, len(current_ids) // self._max_cluster_size)
            labels = kmeans(vectors, n_clusters, seed=self._seed)

            next_ids: list[str] = []
            for c in range(n_clusters):
                members = [cid for cid, lab in zip(current_ids, labels) if lab == c]
                if len(members) < 2:
                    continue

                leaves: list[str] = []
                for cid in members:
                    leaves.extend(self.attribution.get(cid, (cid,)))

                try:
                    summary = self._summarise([out[cid] for cid in members])
                except Exception:
                    self.failures += 1
                    continue
                if not summary:
                    continue

                summary_id = f"{self.ID_PREFIX}::L{level + 1}::{c}"
                out[summary_id] = summary
                self.attribution[summary_id] = tuple(dict.fromkeys(leaves))
                next_ids.append(summary_id)

            if not next_ids:
                break
            current_ids = next_ids

        return out
