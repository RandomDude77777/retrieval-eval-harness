import os

from retrieval_backend.base import Retriever, RetrievedChunk

_MODEL = "claude-haiku-4-5"

_REWRITE_PROMPT = """You are preparing a search query for retrieval WITHIN a single \
legal contract that has already been identified. The document is already known, so \
terms whose only purpose is naming WHICH document or WHICH parties are pure noise — \
they appear on the contract's title page and in nearly every chunk, so they pull \
retrieval toward the cover page instead of the answer.

Rewrite the question to keep only terms useful for locating the ANSWER inside that \
document. Keep: the substantive concept, legal terms of art, defined terms, and any \
acronym or short name that is likely used in the body text where the answer lives. \
Remove: the agreement's title, the full corporate names of the parties, and filing \
dates.

Return ONLY the rewritten query, no explanation.

Question: {question}"""


class HaikuRewriteRetriever(Retriever):
    def __init__(self, base_retriever: Retriever, model: str = _MODEL):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set — HaikuRewriteRetriever makes real, "
                "billed API calls and will not run without an explicit key."
            )
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError(
                "the `anthropic` package is required for HaikuRewriteRetriever; "
                "it is declared in pyproject.toml"
            ) from exc

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._base = base_retriever
        self._cache: dict[str, str] = {}
        self.api_calls = 0

    def rewrite(self, question: str) -> str:
        if question in self._cache:
            return self._cache[question]
        message = self._client.messages.create(
            model=self._model,
            max_tokens=200,
            messages=[{"role": "user", "content": _REWRITE_PROMPT.format(question=question)}],
        )
        self.api_calls += 1
        rewritten = "".join(
            block.text for block in message.content if getattr(block, "type", None) == "text"
        ).strip()
        result = rewritten or question
        self._cache[question] = result
        return result

    def index(self, chunks: dict[str, str]) -> None:
        self._base.index(chunks)

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        return self._base.retrieve(self.rewrite(query), k)
