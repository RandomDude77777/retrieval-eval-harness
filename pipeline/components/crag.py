from __future__ import annotations

import json
import os
import re

from retrieval_backend.base import RetrievedChunk

_MODEL = "claude-haiku-4-5"
_MAX_CHARS_PER_CANDIDATE = 700

_GRADE_PROMPT = """You are grading whether each numbered passage below could contain \
the answer to a question about a commercial contract.

Question: {question}

{passages}

For each passage return a grade:
  2 = clearly contains or directly bears on the answer
  1 = related but does not itself answer
  0 = irrelevant

Return ONLY a JSON object mapping passage number to grade, e.g. {{"1": 2, "2": 0}}. \
No explanation."""


class CRAGVerifier:

    def __init__(
        self,
        model: str = _MODEL,
        min_grade: int = 1,
        max_candidates: int = 50,
    ) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set — CRAGVerifier makes real, billed API "
                "calls. validity.C_LLM_AVAILABLE catches this before a search "
                "schedules it."
            )
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._min_grade = min_grade
        self._max_candidates = max_candidates
        self.api_calls = 0
        self.failures = 0

    def _grade(self, query: str, candidates: list[RetrievedChunk], texts: dict[str, str]) -> dict[int, int]:
        passages = "\n\n".join(
            f"[{i + 1}] {texts[c.chunk_id][:_MAX_CHARS_PER_CANDIDATE]}"
            for i, c in enumerate(candidates)
        )
        message = self._client.messages.create(
            model=self._model,
            max_tokens=1000,
            messages=[
                {
                    "role": "user",
                    "content": _GRADE_PROMPT.format(question=query, passages=passages),
                }
            ],
        )
        self.api_calls += 1
        raw = "".join(
            b.text for b in message.content if getattr(b, "type", None) == "text"
        )
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            raise ValueError("no JSON object in grader response")
        return {int(k): int(v) for k, v in json.loads(match.group(0)).items()}

    def verify(
        self, query: str, results: list[RetrievedChunk], texts: dict[str, str]
    ) -> list[RetrievedChunk]:
        scorable = [c for c in results if c.chunk_id in texts][: self._max_candidates]
        if not scorable:
            return results

        try:
            grades = self._grade(query, scorable, texts)
        except Exception:
            self.failures += 1
            return results

        kept = [
            c
            for i, c in enumerate(scorable)
            if grades.get(i + 1, self._min_grade) >= self._min_grade
        ]

        if not kept:
            return scorable[:1] + [c for c in results if c not in scorable]

        ungraded = [c for c in results if c not in scorable]
        return kept + ungraded
