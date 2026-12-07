from __future__ import annotations

import os

_MODEL = "claude-haiku-4-5"

_MULTI_QUERY_PROMPT = """You are helping search inside a collection of commercial \
contracts. Rewrite the question below as {n} DIFFERENT search queries that would each \
find the answer.

Make them genuinely different from each other:
- vary the vocabulary, using the terms of art a drafter might actually use
- vary the specificity — one narrow, one broad
- do not simply reorder the same words

Return exactly {n} lines, one query per line, no numbering, no explanation.

Question: {question}"""


class MultiQueryTransform:

    def __init__(self, n_queries: int = 4, model: str = _MODEL) -> None:
        if n_queries < 2:
            raise ValueError(
                f"multi-query needs at least 2 variants to fuse anything; got {n_queries}"
            )
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set — MultiQueryTransform makes real, billed "
                "API calls. pipeline/validity.py's C_LLM_AVAILABLE catches this before "
                "a search schedules it."
            )
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._n = n_queries
        self._cache: dict[str, list[str]] = {}
        self.api_calls = 0

    def transform(self, query: str) -> list[str]:
        if query in self._cache:
            return self._cache[query]

        message = self._client.messages.create(
            model=self._model,
            max_tokens=400,
            messages=[
                {
                    "role": "user",
                    "content": _MULTI_QUERY_PROMPT.format(n=self._n, question=query),
                }
            ],
        )
        self.api_calls += 1
        text = "".join(
            b.text for b in message.content if getattr(b, "type", None) == "text"
        )

        variants = [line.strip() for line in text.splitlines() if line.strip()]
        variants = [v.lstrip("0123456789.)- ").strip() for v in variants]
        variants = [v for v in variants if v]

        result = [query] + variants[: self._n]
        self._cache[query] = result
        return result
