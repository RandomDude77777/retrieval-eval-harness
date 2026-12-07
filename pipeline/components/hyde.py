from __future__ import annotations

import os

_MODEL = "claude-haiku-4-5"

_HYDE_PROMPT = """Write a short passage from a commercial contract that would \
directly answer the question below. Write it in the register of contract prose — \
formal, clause-like, using the terms of art a drafter would use. Do not answer \
the question conversationally, do not hedge, and do not mention that this is \
hypothetical. Invented specifics (names, dates, figures) are fine.

Return ONLY the passage, at most 120 words.

Question: {question}"""


class HyDETransform:

    def __init__(self, model: str = _MODEL, max_words: int = 120) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set — HyDETransform makes real, billed "
                "API calls and will not run without an explicit key. "
                "pipeline/validity.py's C_LLM_AVAILABLE constraint exists to catch "
                "this before a search schedules it."
            )
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError(
                "the `anthropic` package is required for HyDETransform; it is "
                "declared in pyproject.toml"
            ) from exc

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._max_words = max_words
        self._cache: dict[str, str] = {}
        self.api_calls = 0

    def transform(self, query: str) -> str:
        if query in self._cache:
            return self._cache[query]

        message = self._client.messages.create(
            model=self._model,
            max_tokens=300,
            messages=[{"role": "user", "content": _HYDE_PROMPT.format(question=query)}],
        )
        self.api_calls += 1
        passage = "".join(
            block.text for block in message.content if getattr(block, "type", None) == "text"
        ).strip()

        result = passage or query

        self._cache[query] = f"{query} {result}"
        return self._cache[query]
