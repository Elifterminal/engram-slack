"""Tests for the forgetting / consolidation maintenance loop."""

import pytest

from engram.forget import Forgetter
from engram.graph.kg import KnowledgeGraph
from engram.store.vector_store import VectorStore


def test_invalid_halflife_rejected():
    with pytest.raises(ValueError):
        Forgetter(VectorStore(), KnowledgeGraph(), halflife_seconds=0)


def test_decay_lowers_salience_over_time():
    store, graph = VectorStore(), KnowledgeGraph()
    ep = store.add("some memory", salience=0.9)
    fg = Forgetter(store, graph, halflife_seconds=10.0, prune_below=0.0)
    fg.run(now=ep.created_at + 10.0)  # one half-life later
    assert abs(store.get(ep.id).salience - 0.45) < 0.05


def test_pruning_removes_low_salience_old_episodes():
    store, graph = VectorStore(), KnowledgeGraph()
    ep = store.add("forgettable", salience=0.1)
    fg = Forgetter(store, graph, halflife_seconds=10.0, prune_below=0.08)
    report = fg.run(now=ep.created_at + 30.0)  # heavily decayed
    assert report.episodes_pruned == 1
    assert store.get(ep.id) is None


def test_retrieval_protects_from_decay():
    store, graph = VectorStore(), KnowledgeGraph()
    used = store.add("often recalled", salience=0.5)
    unused = store.add("never recalled", salience=0.5)
    for _ in range(5):
        store.touch(used.id)
    fg = Forgetter(store, graph, halflife_seconds=10.0, prune_below=0.0)
    fg.run(now=used.created_at + 20.0)
    # The frequently-accessed memory decays far less.
    assert store.get(used.id).salience > store.get(unused.id).salience


def test_dedupe_collapses_duplicate_facts():
    store, graph = VectorStore(), KnowledgeGraph()
    graph.add("user", "likes", "tea", supersede=False)
    graph.add("user", "likes", "tea", confidence=0.5, supersede=False)  # dup obj
    # Force a second physical row with same object (idempotency normally blocks
    # this; we bypass by inserting directly to simulate drift).
    graph._conn.execute(
        "INSERT INTO facts (id, subject, predicate, obj, confidence, valid_from, "
        "valid_until, source_episode) VALUES ('x','user','likes','tea',0.3,1,NULL,'')"
    )
    graph._conn.commit()
    fg = Forgetter(store, graph)
    report = fg.run()
    assert report.facts_deduped >= 1
    remaining = graph.current("user", "likes")
    assert len(remaining) == 1
    # Keeps the highest-confidence copy.
    assert remaining[0].confidence == max(0.5, 1.0)


def test_promotes_repeatedly_asserted_facts():
    store, graph = VectorStore(), KnowledgeGraph()
    # Same belief asserted from two distinct source episodes.
    graph._conn.execute(
        "INSERT INTO facts (id, subject, predicate, obj, confidence, valid_from, "
        "valid_until, source_episode) VALUES ('a','user','lives_in','tokyo',0.6,1,2,'e1')"
    )
    graph._conn.execute(
        "INSERT INTO facts (id, subject, predicate, obj, confidence, valid_from, "
        "valid_until, source_episode) VALUES ('b','user','lives_in','tokyo',0.6,3,NULL,'e2')"
    )
    graph._conn.commit()
    fg = Forgetter(store, graph, promote_threshold=2)
    report = fg.run()
    assert report.facts_promoted >= 1
    assert graph.get("b").confidence > 0.6
