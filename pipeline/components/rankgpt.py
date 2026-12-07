from __future__ import annotations

import os
import re

from retrieval_backend.base import RetrievedChunk

_MODEL = "claude-haiku-4-5"
_MAX_CHARS_PER_CANDIDATE = 600

_RANK_PROMPT = """Rank the numbered passages below by how likely each is to contain \
the answer to the question. Compare them against each other, not in isolation.

Question: {question}

{passages}

Return ONLY the passage numbers in order, best first, comma-separated. \
Include every number exactly once. Example: 3,1,4,2"""


class RankGPTReranker:

    def __init__(
        self, model: str = _MODEL, max_candidates: int = 30, window: int | None = None
    ) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set — RankGPTReranker makes real, billed "
                "API calls. validity.C_LLM_AVAILABLE catches this first."
            )
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._max_candidates = max_candidates
        self._window = window or max_candidates
        self.api_calls = 0
        self.failures = 0

    def _order(self, query: str, candidates: list[RetrievedChunk], texts: dict[str, str]) -> list[int]:
        passages = "\n\n".join(
            f"[{i + 1}] {texts[c.chunk_id][:_MAX_CHARS_PER_CANDIDATE]}"
            for i, c in enumerate(candidates)
        )
        message = self._client.messages.create(
            model=self._model,
            max_tokens=500,
            messages=[
                {
                    "role": "user",
                    "content": _RANK_PROMPT.format(question=query, passages=passages),
                }
            ],
        )
        self.api_calls += 1
        raw = "".join(
            b.text for b in message.content if getattr(b, "type", None) == "text"
        )
        numbers = [int(n) for n in re.findall(r"\d+", raw)]

        seen: set[int] = set()
        order: list[int] = []
        for n in numbers:
            idx = n - 1
            if 0 <= idx < len(candidates) and idx not in seen:
                seen.add(idx)
                order.append(idx)
        order.extend(i for i in range(len(candidates)) if i not in seen)
        return order

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        texts: dict[str, str],
        k: int,
    ) -> list[RetrievedChunk]:
        scorable = [c for c in candidates if c.chunk_id in texts][: self._max_candidates]
        if len(scorable) <= 1:
            return candidates[:k]

        try:
            order = self._order(query, scorable, texts)
        except Exception:
            self.failures += 1
            return candidates[:k]

        ranked = [
            RetrievedChunk(chunk_id=scorable[i].chunk_id, score=float(len(order) - rank))
            for rank, i in enumerate(order)
        ]
        return ranked[:k]
