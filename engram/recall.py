"""Recall: hybrid retrieve (vector + KG) → LLM rerank → compact context.

Given a query (the agent's current user turn), Engram pulls candidate memories
from both tiers:

* **Semantic/episodic** — vector search over raw episodes.
* **Knowledge graph** — current facts whose terms overlap the query.

Candidates are then reranked by the LLM provider for relevance to the query,
and the top results are rendered into a compact, token-cheap **memory context**
block ready to splice into an agent prompt. Facts are favoured over raw
episodes because they're denser and already de-duplicated.

This is the read path. Like the rest of Engram it depends only on the abstract
provider, so the rerank step is whatever model is plugged in.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from engram.graph.kg import Fact, KnowledgeGraph
from engram.llm.provider import LLMProvider
from engram.store.vector_store import Episode, VectorStore

# Human-readable phrasing for KG predicates when rendering the context block.
_PREDICATE_PHRASES = {
    "name": "name is",
    "lives_in": "lives in",
    "works_at": "works at",
    "job_title": "is a",
    "has_pet": "has a pet",
    "pet_name": "has a pet named",
    "allergic_to": "is allergic to",
    "prefers": "prefers",
    "favorite_language": "favorite programming language is",
    "favorite_color": "favorite color is",
    "likes": "likes",
    "dislikes": "dislikes",
    "uses": "uses",
    "goal": "wants to",
}


@dataclass(frozen=True)
class RecallResult:
    """Everything recall produced, for prompting *and* for the inspector UI."""

    query: str
    facts: list[Fact] = field(default_factory=list)
    episodes: list[Episode] = field(default_factory=list)
    context: str = ""


class Recaller:
    """Read path: query in, compact memory context out."""

    def __init__(
        self,
        store: VectorStore,
        graph: KnowledgeGraph,
        provider: LLMProvider,
    ) -> None:
        self._store = store
        self._graph = graph
        self._provider = provider

    def recall(
        self,
        query: str,
        *,
        max_facts: int = 5,
        max_episodes: int = 3,
        vector_pool: int = 8,
    ) -> RecallResult:
        """Retrieve and rank memory relevant to ``query``.

        ``vector_pool`` is how many episodes to pull before reranking; the
        reranker then trims to ``max_episodes``.
        """
        facts = self._recall_facts(query, max_facts)
        episodes = self._recall_episodes(query, max_episodes, vector_pool)
        context = self._render(facts, episodes)
        return RecallResult(
            query=query, facts=facts, episodes=episodes, context=context
        )

    # --- retrieval helpers ------------------------------------------- #

    def _recall_facts(self, query: str, max_facts: int) -> list[Fact]:
        candidates = self._graph.query(query, limit=max_facts * 3)
        if not candidates:
            return []
        rendered = [self._fact_phrase(f) for f in candidates]
        order = self._provider.rerank(query, rendered, top_k=max_facts)
        return [candidates[i] for i in order]

    def _recall_episodes(
        self, query: str, max_episodes: int, vector_pool: int
    ) -> list[Episode]:
        hits = self._store.search(query, top_k=vector_pool, touch=True)
        if not hits:
            return []
        episodes = self._drop_superseded([h.episode for h in hits])
        if not episodes:
            return []
        texts = [e.text for e in episodes]
        order = self._provider.rerank(query, texts, top_k=max_episodes)
        return [episodes[i] for i in order]

    def _drop_superseded(self, episodes: list[Episode]) -> list[Episode]:
        """Hide raw episodes that contradict a current KG belief.

        The KG is authoritative for facts: once "lives in Tokyo" is superseded
        by "lives in Berlin", surfacing the old Tokyo utterance would leak a
        stale answer into the prompt. We suppress any episode that mentions a
        *closed* object whose slot now holds a different current fact.
        """
        stale_terms: set[str] = set()
        for fact in self._graph.all_current():
            for past in self._graph.history(fact.subject, fact.predicate):
                if not past.is_current and past.obj.lower() != fact.obj.lower():
                    stale_terms.add(past.obj.lower())
        if not stale_terms:
            return episodes
        kept = []
        for ep in episodes:
            low = ep.text.lower()
            if any(term in low for term in stale_terms):
                continue
            kept.append(ep)
        return kept

    # --- rendering ---------------------------------------------------- #

    def _fact_phrase(self, fact: Fact) -> str:
        phrase = _PREDICATE_PHRASES.get(fact.predicate, fact.predicate.replace("_", " "))
        subject = "User" if fact.subject.lower() in {"user", "i"} else fact.subject
        return f"{subject} {phrase} {fact.obj}".strip()

    def _render(self, facts: list[Fact], episodes: list[Episode]) -> str:
        """Render a compact context block for prompt injection."""
        if not facts and not episodes:
            return ""

        lines: list[str] = ["[Known facts about the user]"]
        if facts:
            for fact in facts:
                lines.append(f"- {self._fact_phrase(fact)}")
        else:
            lines.append("- (none recorded)")

        if episodes:
            lines.append("")
            lines.append("[Relevant past statements]")
            for ep in episodes:
                lines.append(f'- {ep.speaker}: "{ep.text.strip()}"')

        return "\n".join(lines)
