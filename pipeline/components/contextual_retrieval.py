from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

_MODEL = "claude-haiku-4-5"
_MAX_CONCURRENCY = 5

_CONTEXT_PROMPT = """Here is a chunk taken from the contract above.

<chunk>
{chunk}
</chunk>

Write ONE short sentence situating this chunk within the contract — what the \
agreement is, which parties it binds, and what this particular passage covers. \
Write it so that someone searching the contract could find this chunk from the \
sentence alone.

Return ONLY the sentence."""


class ContextualRetrievalAugment:

    def __init__(
        self,
        documents: dict[str, str] | None = None,
        model: str = _MODEL,
        max_concurrency: int = _MAX_CONCURRENCY,
        max_chunks: int | None = None,
    ) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set — ContextualRetrievalAugment makes one "
                "billed API call PER CHUNK and will not run without an explicit key."
            )
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._max_concurrency = max_concurrency
        self._max_chunks = max_chunks
        self._documents = documents or {}
        self.api_calls = 0
        self.failures = 0

    def bind_documents(self, documents: dict[str, str]) -> None:
        if not self._documents:
            self._documents = dict(documents)

    @staticmethod
    def estimate_cost(n_chunks: int, avg_doc_chars: int = 40_000) -> dict:
        cached_read_per_mtok = 0.10
        output_per_mtok = 5.00
        input_tokens = n_chunks * (avg_doc_chars / 4)
        output_tokens = n_chunks * 40
        return {
            "n_chunks": n_chunks,
            "api_calls": n_chunks,
            "assumed_avg_doc_chars": avg_doc_chars,
            "est_cached_input_tokens": int(input_tokens),
            "est_output_tokens": int(output_tokens),
            "est_usd_order_of_magnitude": round(
                input_tokens / 1e6 * cached_read_per_mtok
                + output_tokens / 1e6 * output_per_mtok,
                2,
            ),
            "caveat": "arithmetic on assumed sizes and list prices, not a measured run",
        }

    def _situate(self, chunk_id: str, chunk_text: str) -> str:
        doc_id = chunk_id.split("::")[0]
        document = self._documents.get(doc_id, "")

        system = []
        if document:
            system = [
                {
                    "type": "text",
                    "text": f"<contract>\n{document}\n</contract>",
                    "cache_control": {"type": "ephemeral"},
                }
            ]

        message = self._client.messages.create(
            model=self._model,
            max_tokens=150,
            system=system,
            messages=[{"role": "user", "content": _CONTEXT_PROMPT.format(chunk=chunk_text)}],
        )
        self.api_calls += 1
        return "".join(
            b.text for b in message.content if getattr(b, "type", None) == "text"
        ).strip()

    def augment(self, chunks: dict[str, str]) -> dict[str, str]:
        items = list(chunks.items())
        if self._max_chunks is not None:
            items = items[: self._max_chunks]
        targets = dict(items)

        def one(item: tuple[str, str]) -> tuple[str, str]:
            chunk_id, text = item
            try:
                blurb = self._situate(chunk_id, text)
            except Exception:
                self.failures += 1
                return chunk_id, text
            return chunk_id, f"{blurb}\n\n{text}" if blurb else text

        with ThreadPoolExecutor(max_workers=self._max_concurrency) as pool:
            results = dict(pool.map(one, targets.items()))

        return {cid: results.get(cid, text) for cid, text in chunks.items()}
