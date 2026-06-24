"""Forgetting + consolidation loop — the differentiator vs. plain RAG.

Plain vector RAG only ever grows. Engram actively maintains its memory:

* **Decay** — episode salience drifts down over time, faster for memories that
  are never retrieved. Recall bumps access stats (via ``store.touch``), so
  useful memories naturally resist decay ("use it or lose it").
* **Prune** — episodes whose decayed salience falls below a floor are deleted.
  Facts in the KG are *not* deleted by decay; they're durable beliefs.
* **Dedupe / merge** — collapse duplicate current facts in the same slot,
  keeping the highest-confidence / most-recent one.
* **Promote** — a fact repeatedly asserted across multiple episodes is more
  trustworthy; bump its confidence (episodic → semantic promotion).

Run this periodically (e.g. end of session). It depends only on the store and
graph, not on any model, so it's fully offline and deterministic.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from engram.graph.kg import KnowledgeGraph
from engram.store.vector_store import Episode, VectorStore

# One "age unit" for decay. Default ~ one day; tests pass a tiny value.
_DEFAULT_HALFLIFE_SECONDS = 60 * 60 * 24


@dataclass(frozen=True)
class ForgetReport:
    """Summary of one maintenance pass, for logging / the inspector UI."""

    episodes_decayed: int = 0
    episodes_pruned: int = 0
    facts_deduped: int = 0
    facts_promoted: int = 0


class Forgetter:
    """Runs the decay/dedupe/merge/promote maintenance pass."""

    def __init__(
        self,
        store: VectorStore,
        graph: KnowledgeGraph,
        *,
        prune_below: float = 0.08,
        halflife_seconds: float = _DEFAULT_HALFLIFE_SECONDS,
        promote_threshold: int = 2,
    ) -> None:
        if halflife_seconds <= 0:
            raise ValueError("halflife_seconds must be positive")
        self._store = store
        self._graph = graph
        self._prune_below = prune_below
        self._halflife = halflife_seconds
        self._promote_threshold = promote_threshold

    def run(self, *, now: float | None = None) -> ForgetReport:
        """Execute a full maintenance pass and return a report."""
        now = time.time() if now is None else now
        decayed, pruned = self._decay_and_prune(now)
        deduped = self._dedupe_facts()
        promoted = self._promote_repeated_facts()
        return ForgetReport(
            episodes_decayed=decayed,
            episodes_pruned=pruned,
            facts_deduped=deduped,
            facts_promoted=promoted,
        )

    # --- episode decay / prune --------------------------------------- #

    def _decay_and_prune(self, now: float) -> tuple[int, int]:
        decayed = 0
        pruned = 0
        for ep in self._store.all():
            new_salience = self._decayed_salience(ep, now)
            if new_salience < self._prune_below:
                self._store.delete(ep.id)
                pruned += 1
                continue
            if abs(new_salience - ep.salience) > 1e-9:
                self._store.update_salience(ep.id, new_salience)
                decayed += 1
        return decayed, pruned

    def _decayed_salience(self, ep: Episode, now: float) -> float:
        """Exponential decay on age, slowed by retrieval usage.

        Each retrieval (access_count) effectively halves the age the memory
        has 'felt', so frequently-recalled memories barely decay.
        """
        age = max(0.0, now - ep.created_at)
        usage_relief = 0.5 ** min(ep.access_count, 8)  # caps the relief
        effective_age = age * usage_relief
        factor = 0.5 ** (effective_age / self._halflife)
        return _clamp(ep.salience * factor)

    # --- fact dedupe / promote --------------------------------------- #

    def _dedupe_facts(self) -> int:
        """Collapse duplicate current facts sharing the same slot + object."""
        by_key: dict[tuple[str, str, str], list] = {}
        for fact in self._graph.all_current():
            key = (fact.subject.lower(), fact.predicate.lower(), fact.obj.lower())
            by_key.setdefault(key, []).append(fact)

        removed = 0
        for dupes in by_key.values():
            if len(dupes) < 2:
                continue
            # Keep the most confident, then the most recent; drop the rest.
            keeper = max(dupes, key=lambda f: (f.confidence, f.valid_from))
            for fact in dupes:
                if fact.id != keeper.id:
                    self._graph.delete(fact.id)
                    removed += 1
        return removed

    def _promote_repeated_facts(self) -> int:
        """Bump confidence of facts asserted from >= threshold distinct episodes.

        We approximate 'repeated assertion' by counting how many distinct
        source episodes back a given (subject, predicate, object) across the
        full history. Repeated episodic evidence => stronger semantic belief.
        """
        # Count distinct source episodes per (slot, object) over all history.
        counts: dict[tuple[str, str, str], set[str]] = {}
        for fact in self._graph.all_history():
            key = (fact.subject.lower(), fact.predicate.lower(), fact.obj.lower())
            counts.setdefault(key, set()).add(fact.source_episode or fact.id)

        promoted = 0
        for fact in self._graph.all_current():
            key = (fact.subject.lower(), fact.predicate.lower(), fact.obj.lower())
            support = len(counts.get(key, set()))
            if support >= self._promote_threshold and fact.confidence < 0.99:
                boosted = min(0.99, fact.confidence + 0.05 * support)
                self._graph.set_confidence(fact.id, boosted)
                promoted += 1
        return promoted


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))
