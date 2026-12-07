from __future__ import annotations

import os

from retrieval_backend.haiku_rewrite import _MODEL, _REWRITE_PROMPT


class HaikuRewriteTransform:

    def __init__(self, model: str = _MODEL) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set — HaikuRewriteTransform makes real, "
                "billed API calls and will not run without an explicit key."
            )
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError(
                "the `anthropic` package is required for HaikuRewriteTransform; "
                "it is declared in pyproject.toml"
            ) from exc

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._cache: dict[str, str] = {}
        self.api_calls = 0

    def transform(self, query: str) -> str:
        if query in self._cache:
            return self._cache[query]
        message = self._client.messages.create(
            model=self._model,
            max_tokens=200,
            messages=[{"role": "user", "content": _REWRITE_PROMPT.format(question=query)}],
        )
        self.api_calls += 1
        rewritten = "".join(
            block.text for block in message.content if getattr(block, "type", None) == "text"
        ).strip()
        self._cache[query] = rewritten or query
        return self._cache[query]
