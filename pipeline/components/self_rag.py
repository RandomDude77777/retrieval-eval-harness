from __future__ import annotations

import json
import os
import re

from retrieval_backend.base import RetrievedChunk

_MODEL = "claude-haiku-4-5"
_MAX_CHARS_PER_CANDIDATE = 700

_REFLECT_PROMPT = """For each numbered passage, emit two reflection judgements about \
whether it helps answer the question.

Question: {question}

{passages}

For each passage return:
  "isrel"    — "relevant" or "irrelevant": is the passage on-topic for the question?
  "issup"    — "full", "partial", or "none": does it contain the specific facts asked for?

Return ONLY a JSON object keyed by passage number, e.g.
{{"1": {{"isrel": "relevant", "issup": "full"}}, "2": {{"isrel": "irrelevant", "issup": "none"}}}}"""

_SUPPORT_ORDER = {"none": 0, "partial": 1, "full": 2}


class SelfRAGVerifier:

    def __init__(
        self,
        model: str = _MODEL,
        min_support: str = "partial",
        require_relevant: bool = True,
        max_candidates: int = 50,
    ) -> None:
        if min_support not in _SUPPORT_ORDER:
            raise ValueError(
                f"min_support must be one of {sorted(_SUPPORT_ORDER)}; got {min_support!r}"
            )
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set — SelfRAGVerifier makes real, billed API "
                "calls. validity.C_LLM_AVAILABLE catches this first."
            )
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._min_support = _SUPPORT_ORDER[min_support]
        self._require_relevant = require_relevant
        self._max_candidates = max_candidates
        self.api_calls = 0
        self.failures = 0

    def _reflect(
        self, query: str, candidates: list[RetrievedChunk], texts: dict[str, str]
    ) -> dict[int, dict]:
        passages = "\n\n".join(
            f"[{i + 1}] {texts[c.chunk_id][:_MAX_CHARS_PER_CANDIDATE]}"
            for i, c in enumerate(candidates)
        )
        message = self._client.messages.create(
            model=self._model,
            max_tokens=1200,
            messages=[
                {
                    "role": "user",
                    "content": _REFLECT_PROMPT.format(question=query, passages=passages),
                }
            ],
        )
        self.api_calls += 1
        raw = "".join(
            b.text for b in message.content if getattr(b, "type", None) == "text"
        )
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            raise ValueError("no JSON object in reflection response")
        return {int(k): v for k, v in json.loads(match.group(0)).items()}

    def _keeps(self, judgement: dict | None) -> bool:
        if not isinstance(judgement, dict):
            return True
        if self._require_relevant and judgement.get("isrel") == "irrelevant":
            return False
        support = _SUPPORT_ORDER.get(str(judgement.get("issup", "full")).lower(), 2)
        return support >= self._min_support

    def verify(
        self, query: str, results: list[RetrievedChunk], texts: dict[str, str]
    ) -> list[RetrievedChunk]:
        scorable = [c for c in results if c.chunk_id in texts][: self._max_candidates]
        if not scorable:
            return results

        try:
            judgements = self._reflect(query, scorable, texts)
        except Exception:
            self.failures += 1
            return results

        kept = [c for i, c in enumerate(scorable) if self._keeps(judgements.get(i + 1))]

        if not kept:
            kept = scorable[:1]

        ungraded = [c for c in results if c not in scorable]
        return kept + ungraded
