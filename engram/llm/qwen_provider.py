"""QwenProvider — the production cognition backend (NOT used in local dev).

This module is the *single* place an external AI API is touched. It is left
unwired on purpose: the entire Engram core runs and is tested against
:class:`~engram.llm.provider.StubLLM` with no network access. When the Qwen
Cloud account + credits exist, fill in the three calls below and pass an
instance to ``Engram(provider=QwenProvider(...))`` — nothing else changes.

The class deliberately raises if you try to use it without an explicit API
key, so it can never fire accidentally during offline development or tests.

Implementation notes for the swap (do this in the deploy phase only):

* ``extract_facts`` — prompt Qwen to return a JSON list of
  {subject, predicate, object, negated, confidence}; parse into ExtractedFact.
* ``score_salience`` — prompt for a 0..1 keep-worthiness score, or compute it
  from a small rubric the model fills in.
* ``rerank`` — ask Qwen to order candidate snippets by relevance to the query
  and return indices; fall back to the stub's lexical rerank on parse failure.

Use the OpenAI-compatible DashScope endpoint or the Qwen SDK. Keep the JSON
contracts identical to the stub's outputs so behaviour stays comparable.
"""

from __future__ import annotations

from engram.llm.provider import ExtractedFact, LLMProvider, StubLLM


class QwenProvider(LLMProvider):
    """Cognition via Qwen models. Requires an explicit API key to construct.

    Until the API calls are wired, methods raise NotImplementedError so this
    can never silently substitute for the stub. The stub is held as a
    deterministic fallback for the rerank step once wiring begins.
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "qwen-plus",
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ) -> None:
        if not api_key:
            raise ValueError(
                "QwenProvider needs an explicit api_key. The offline core uses "
                "StubLLM; only wire Qwen in the deploy phase."
            )
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._fallback = StubLLM()  # used for graceful rerank fallback

    def name(self) -> str:
        return f"qwen:{self._model}"

    def extract_facts(self, text: str, *, speaker: str = "user") -> list[ExtractedFact]:
        raise NotImplementedError(
            "Wire the Qwen JSON-mode fact-extraction call here in the deploy "
            "phase. Until then, use StubLLM for all offline work."
        )

    def score_salience(self, text: str) -> float:
        raise NotImplementedError(
            "Wire the Qwen salience-scoring call here in the deploy phase."
        )

    def rerank(self, query: str, candidates: list[str], *, top_k: int) -> list[int]:
        raise NotImplementedError(
            "Wire the Qwen rerank call here; on parse failure fall back to "
            "self._fallback.rerank(query, candidates, top_k=top_k)."
        )
