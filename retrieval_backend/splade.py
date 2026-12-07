from __future__ import annotations

from collections import defaultdict

import numpy as np

from retrieval_backend.base import Retriever, RetrievedChunk

_MODEL = "naver/splade-cocondenser-ensembledistil"

_MIN_WEIGHT = 0.01


class SpladeRetriever(Retriever):
    def __init__(
        self, model_name: str = _MODEL, min_weight: float = _MIN_WEIGHT, batch_size: int = 16
    ) -> None:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForMaskedLM.from_pretrained(model_name)
        self._model.eval()
        self._min_weight = min_weight
        self._batch_size = batch_size

        self._chunk_ids: list[str] = []
        self._postings: dict[int, list[tuple[int, float]]] = defaultdict(list)

    def _encode(self, texts: list[str]) -> list[dict[int, float]]:
        torch = self._torch
        out: list[dict[int, float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            encoded = self._tokenizer(
                batch, return_tensors="pt", truncation=True, max_length=512, padding=True
            )
            with torch.no_grad():
                logits = self._model(**encoded).logits
            weights = torch.log1p(torch.relu(logits))
            mask = encoded["attention_mask"].unsqueeze(-1)
            pooled = (weights * mask).max(dim=1).values
            for row in pooled:
                nz = torch.nonzero(row > self._min_weight).squeeze(-1)
                out.append({int(i): float(row[i]) for i in nz})
        return out

    def index(self, chunks: dict[str, str]) -> None:
        self._chunk_ids = list(chunks.keys())
        self._postings = defaultdict(list)
        representations = self._encode([chunks[cid] for cid in self._chunk_ids])
        for position, representation in enumerate(representations):
            for term, weight in representation.items():
                self._postings[term].append((position, weight))

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if not self._chunk_ids:
            raise RuntimeError("index() must be called before retrieve()")

        query_representation = self._encode([query])[0]
        scores = np.zeros(len(self._chunk_ids), dtype=np.float32)
        for term, query_weight in query_representation.items():
            for position, chunk_weight in self._postings.get(term, ()):
                scores[position] += query_weight * chunk_weight

        k = min(k, len(self._chunk_ids))
        top = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
        top = top[np.argsort(-scores[top])]
        return [
            RetrievedChunk(chunk_id=self._chunk_ids[i], score=float(scores[i]))
            for i in top
        ]
