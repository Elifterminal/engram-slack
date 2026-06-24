"""Tests for the consolidation (write) path."""

from engram.consolidate import Consolidator
from engram.graph.kg import KnowledgeGraph
from engram.llm.provider import StubLLM
from engram.store.vector_store import VectorStore


def _make():
    store = VectorStore()
    graph = KnowledgeGraph()
    return Consolidator(store, graph, StubLLM()), store, graph


def test_consolidate_stores_episode_and_facts():
    con, store, graph = _make()
    result = con.consolidate("My name is Bobby and I live in Tokyo.", session_id="s1")
    assert result is not None
    assert store.count() == 1
    assert result.episode.session_id == "s1"
    facts = {(f.predicate, f.obj) for f in graph.all_current()}
    assert ("name", "bobby") in facts
    assert ("lives_in", "tokyo") in facts


def test_consolidate_assigns_salience():
    con, store, graph = _make()
    high = con.consolidate("I am allergic to peanuts.")
    assert high.salience > 0.5


def test_negation_invalidates_existing_fact():
    con, store, graph = _make()
    con.consolidate("I use Postgres.")
    assert graph.current("user", "uses")[0].obj == "postgres"
    result = con.consolidate("I no longer use Postgres.")
    assert result.facts_invalidated >= 1
    assert graph.current("user", "uses") == []


def test_filler_still_stored_but_low_salience_default():
    con, store, graph = _make()
    result = con.consolidate("hi thanks")
    # With default min_store_salience=0, even filler is stored (forget prunes it).
    assert result is not None
    assert result.salience < 0.2
    assert len(result.facts_added) == 0


def test_min_store_salience_drops_filler():
    store, graph = VectorStore(), KnowledgeGraph()
    con = Consolidator(store, graph, StubLLM(), min_store_salience=0.2)
    assert con.consolidate("hi thanks") is None
    assert store.count() == 0
