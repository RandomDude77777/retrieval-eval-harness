from __future__ import annotations

from retrieval_backend.base import RetrievedChunk

_MODEL = "castorini/monot5-base-msmarco"

_TEMPLATE = "Query: {query} Document: {document} Relevant:"

_MAX_DOC_CHARS = 2_000


class MonoT5Reranker:

    def __init__(self, model_name: str = _MODEL, batch_size: int = 8) -> None:
        import torch
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = T5ForConditionalGeneration.from_pretrained(model_name)
        self._model.eval()
        self._batch_size = batch_size

        self._true_id = self._tokenizer.encode("true", add_special_tokens=False)[0]
        self._false_id = self._tokenizer.encode("false", add_special_tokens=False)[0]

    def _score(self, query: str, documents: list[str]) -> list[float]:
        torch = self._torch
        scores: list[float] = []
        for start in range(0, len(documents), self._batch_size):
            batch = documents[start : start + self._batch_size]
            prompts = [
                _TEMPLATE.format(query=query, document=d[:_MAX_DOC_CHARS]) for d in batch
            ]
            encoded = self._tokenizer(
                prompts, return_tensors="pt", truncation=True, max_length=512, padding=True
            )
            decoder_input = torch.zeros(
                (len(batch), 1), dtype=torch.long, device=encoded["input_ids"].device
            )
            with torch.no_grad():
                logits = self._model(**encoded, decoder_input_ids=decoder_input).logits
            first = logits[:, 0, :]
            pair = torch.stack([first[:, self._false_id], first[:, self._true_id]], dim=1)
            probabilities = torch.softmax(pair, dim=1)[:, 1]
            scores.extend(float(p) for p in probabilities)
        return scores

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        texts: dict[str, str],
        k: int,
    ) -> list[RetrievedChunk]:
        scorable = [c for c in candidates if c.chunk_id in texts]
        if not scorable:
            return candidates[:k]

        scores = self._score(query, [texts[c.chunk_id] for c in scorable])
        rescored = [
            RetrievedChunk(chunk_id=c.chunk_id, score=s) for c, s in zip(scorable, scores)
        ]
        rescored.sort(key=lambda c: (-c.score, c.chunk_id))
        return rescored[:k]
