"""Engram facade — the one object an agent integration touches.

Wires together the store, graph, provider, consolidator, recaller, and
forgetter. This is the drop-in surface: construct one ``Engram``, call
``observe(text)`` as the conversation happens, ``recall(query)`` to get a
memory-context block for the prompt, and ``maintain()`` between sessions.

Swapping in Qwen is a one-liner: pass ``provider=QwenProvider(...)``. Swapping
the embedder is likewise ``store=VectorStore(embedder=...)``-style, but the
default constructor keeps the common case trivial.
"""

from __future__ import annotations

from typing import Optional

from engram.consolidate import ConsolidationResult, Consolidator
from engram.forget import ForgetReport, Forgetter
from engram.graph.kg import KnowledgeGraph
from engram.llm.provider import LLMProvider, StubLLM
from engram.recall import RecallResult, Recaller
from engram.store.embedder import Embedder
from engram.store.vector_store import VectorStore


class Engram:
    """Drop-in long-term memory layer for an AI agent."""

    def __init__(
        self,
        *,
        provider: Optional[LLMProvider] = None,
        store_path: str = ":memory:",
        graph_path: str = ":memory:",
        embedder: Optional[Embedder] = None,
    ) -> None:
        self.provider: LLMProvider = provider or StubLLM()
        self.store = VectorStore(path=store_path, embedder=embedder)
        self.graph = KnowledgeGraph(path=graph_path)
        self._consolidator = Consolidator(self.store, self.graph, self.provider)
        self._recaller = Recaller(self.store, self.graph, self.provider)
        self._forgetter = Forgetter(self.store, self.graph)

    def observe(
        self, text: str, *, speaker: str = "user", session_id: str = ""
    ) -> ConsolidationResult | None:
        """Consolidate one conversation turn into memory (write path)."""
        return self._consolidator.consolidate(
            text, speaker=speaker, session_id=session_id
        )

    def recall(
        self,
        query: str,
        *,
        max_facts: int = 5,
        max_episodes: int = 3,
        vector_pool: int = 8,
    ) -> RecallResult:
        """Retrieve a compact memory context for ``query`` (read path)."""
        return self._recaller.recall(
            query,
            max_facts=max_facts,
            max_episodes=max_episodes,
            vector_pool=vector_pool,
        )

    def maintain(self, *, now: Optional[float] = None) -> ForgetReport:
        """Run the forgetting/consolidation maintenance pass."""
        return self._forgetter.run(now=now)

    def close(self) -> None:
        self.store.close()
        self.graph.close()
