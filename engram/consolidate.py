"""Consolidation: turn a raw conversation turn into durable memory.

For each incoming episode we:

1. **Score salience** via the LLM provider — how worth-keeping is this turn?
2. **Store the raw episode** in the vector store (always, but tagged with its
   salience so the forgetting loop can prune low-value ones later).
3. **Extract facts/entities** via the provider and write them to the KG,
   superseding stale beliefs and applying negations as invalidations.

This is the write path of Engram. It depends only on the abstract provider, so
the same code runs against the stub or a real Qwen model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from engram.graph.kg import Fact, KnowledgeGraph
from engram.llm.provider import LLMProvider
from engram.store.vector_store import Episode, VectorStore


@dataclass(frozen=True)
class ConsolidationResult:
    """What consolidating one turn produced — handy for the inspector UI."""

    episode: Episode
    salience: float
    facts_added: list[Fact] = field(default_factory=list)
    facts_invalidated: int = 0


class Consolidator:
    """Write path: episode in, structured memory out."""

    def __init__(
        self,
        store: VectorStore,
        graph: KnowledgeGraph,
        provider: LLMProvider,
        *,
        min_store_salience: float = 0.0,
    ) -> None:
        self._store = store
        self._graph = graph
        self._provider = provider
        # Episodes below this never get stored at all (pure filler). Default 0
        # keeps everything; the forgetting loop does the real pruning later.
        self._min_store_salience = min_store_salience

    def consolidate(
        self,
        text: str,
        *,
        speaker: str = "user",
        session_id: str = "",
    ) -> ConsolidationResult | None:
        """Consolidate one utterance. Returns None if it was dropped as filler."""
        salience = self._provider.score_salience(text)

        if salience < self._min_store_salience:
            return None

        episode = self._store.add(
            text,
            speaker=speaker,
            salience=salience,
            session_id=session_id,
        )

        added: list[Fact] = []
        invalidated = 0
        for ef in self._provider.extract_facts(text, speaker=speaker):
            if ef.negated:
                invalidated += self._graph.invalidate(
                    ef.subject, ef.predicate, obj=ef.obj
                )
                continue
            # Adding a differing object in an existing slot supersedes the old
            # belief; count those supersessions as invalidations for the report.
            superseded = bool(self._graph.current(ef.subject, ef.predicate))
            fact = self._graph.add(
                ef.subject,
                ef.predicate,
                ef.obj,
                confidence=ef.confidence,
                source_episode=episode.id,
            )
            if superseded and fact.obj.lower() == ef.obj.lower():
                # A new fact filled an already-occupied slot with a new value.
                prior = [
                    h for h in self._graph.history(ef.subject, ef.predicate)
                    if not h.is_current
                ]
                if prior:
                    invalidated += 1
            added.append(fact)

        return ConsolidationResult(
            episode=episode,
            salience=salience,
            facts_added=added,
            facts_invalidated=invalidated,
        )
