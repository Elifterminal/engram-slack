"""Tests for the temporal knowledge graph."""

from engram.graph.kg import KnowledgeGraph


def test_add_and_current():
    kg = KnowledgeGraph()
    f = kg.add("user", "lives_in", "Tokyo", source_episode="e1")
    assert f.is_current
    assert f.source_episode == "e1"
    current = kg.current("user", "lives_in")
    assert len(current) == 1
    assert current[0].obj == "Tokyo"


def test_add_is_idempotent_for_same_belief():
    kg = KnowledgeGraph()
    f1 = kg.add("user", "lives_in", "Tokyo")
    f2 = kg.add("user", "lives_in", "Tokyo")
    assert f1.id == f2.id
    assert kg.count() == 1


def test_supersede_closes_old_fact():
    kg = KnowledgeGraph()
    old = kg.add("user", "lives_in", "Tokyo", timestamp=100.0)
    new = kg.add("user", "lives_in", "Berlin", timestamp=200.0)
    # Only one current fact in the slot, and it's the new one.
    current = kg.current("user", "lives_in")
    assert len(current) == 1
    assert current[0].obj == "Berlin"
    # The old fact is closed, not deleted.
    reloaded = kg.get(old.id)
    assert reloaded.valid_until == 200.0
    assert not reloaded.is_current
    assert kg.count(current_only=False) == 2


def test_history_returns_full_timeline():
    kg = KnowledgeGraph()
    kg.add("user", "lives_in", "Tokyo", timestamp=100.0)
    kg.add("user", "lives_in", "Berlin", timestamp=200.0)
    hist = kg.history("user", "lives_in")
    assert [f.obj for f in hist] == ["Tokyo", "Berlin"]


def test_invalidate_closes_without_replacement():
    kg = KnowledgeGraph()
    kg.add("user", "uses", "Postgres", timestamp=100.0)
    closed = kg.invalidate("user", "uses", obj="Postgres", timestamp=150.0)
    assert closed == 1
    assert kg.current("user", "uses") == []


def test_invalidate_specific_object_only():
    kg = KnowledgeGraph()
    kg.add("user", "likes", "tea", supersede=False)
    kg.add("user", "likes", "coffee", supersede=False)
    kg.invalidate("user", "likes", obj="tea")
    remaining = {f.obj for f in kg.current("user", "likes")}
    assert remaining == {"coffee"}


def test_query_ranks_by_term_overlap():
    kg = KnowledgeGraph()
    kg.add("user", "lives_in", "Tokyo")
    kg.add("user", "works_at", "Anthropic")
    results = kg.query("where does the user live tokyo")
    assert results
    assert results[0].obj == "Tokyo"


def test_persistence(tmp_path):
    path = str(tmp_path / "kg.db")
    kg1 = KnowledgeGraph(path=path)
    kg1.add("user", "name", "Bobby")
    kg1.close()
    kg2 = KnowledgeGraph(path=path)
    assert kg2.current("user", "name")[0].obj == "Bobby"
