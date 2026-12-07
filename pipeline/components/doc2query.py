from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

_MODEL = "claude-haiku-4-5"
_MAX_CONCURRENCY = 5

_DOC2QUERY_PROMPT = """Below is a passage from a commercial contract.

<passage>
{chunk}
</passage>

Write {n} short questions that this passage directly answers. Use the words a \
reader would actually type, not the passage's own phrasing — the point is to \
bridge the gap between how people ask and how contracts are written.

Return exactly {n} lines, one question per line, no numbering."""


class Doc2QueryAugment:

    def __init__(
        self,
        n_queries: int = 3,
        model: str = _MODEL,
        max_concurrency: int = _MAX_CONCURRENCY,
        max_chunks: int | None = None,
    ) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set — Doc2QueryAugment makes one billed API "
                "call PER CHUNK and will not run without an explicit key."
            )
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._n = n_queries
        self._max_concurrency = max_concurrency
        self._max_chunks = max_chunks
        self.api_calls = 0
        self.failures = 0

    @staticmethod
    def estimate_cost(n_chunks: int, avg_chunk_chars: int = 1_800) -> dict:
        input_tokens = n_chunks * (avg_chunk_chars / 4)
        output_tokens = n_chunks * 60
        return {
            "n_chunks": n_chunks,
            "api_calls": n_chunks,
            "est_usd_order_of_magnitude": round(
                input_tokens / 1e6 * 1.00 + output_tokens / 1e6 * 5.00, 2
            ),
            "caveat": "list-price arithmetic on assumed sizes, not a measured run",
        }

    def _predict(self, chunk_text: str) -> list[str]:
        message = self._client.messages.create(
            model=self._model,
            max_tokens=250,
            messages=[
                {
                    "role": "user",
                    "content": _DOC2QUERY_PROMPT.format(
                        chunk=chunk_text[:4000], n=self._n
                    ),
                }
            ],
        )
        self.api_calls += 1
        text = "".join(
            b.text for b in message.content if getattr(b, "type", None) == "text"
        )
        lines = [ln.strip().lstrip("0123456789.)- ").strip() for ln in text.splitlines()]
        return [ln for ln in lines if ln][: self._n]

    def augment(self, chunks: dict[str, str]) -> dict[str, str]:
        items = list(chunks.items())
        if self._max_chunks is not None:
            items = items[: self._max_chunks]

        def one(item: tuple[str, str]) -> tuple[str, str]:
            chunk_id, text = item
            try:
                queries = self._predict(text)
            except Exception:
                self.failures += 1
                return chunk_id, text
            if not queries:
                return chunk_id, text
            return chunk_id, text + "\n\n" + "\n".join(queries)

        with ThreadPoolExecutor(max_workers=self._max_concurrency) as pool:
            results = dict(pool.map(one, items))

        return {cid: results.get(cid, text) for cid, text in chunks.items()}
