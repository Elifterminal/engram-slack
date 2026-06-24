"""Tests for the recall (read) path."""

from engram.memory import Engram


def _seed(mem: Engram):
    mem.observe("My name is Bobby and I live in Tokyo.", session_id="s1")
    mem.observe("I work at Anthropic as a researcher.", session_id="s1")
    mem.observe("I am allergic to peanuts.", session_id="s1")
    mem.observe("My favorite programming language is Python.", session_id="s1")


def test_recall_returns_relevant_facts():
    mem = Engram()
    _seed(mem)
    result = mem.recall("Where does the user live?")
    objs = {f.obj for f in result.facts}
    assert "tokyo" in objs


def test_recall_context_is_nonempty_and_readable():
    mem = Engram()
    _seed(mem)
    ctx = mem.recall("Tell me about the user's allergies").context
    assert "Known facts about the user" in ctx
    assert "peanuts" in ctx.lower()


def test_recall_empty_memory_yields_empty_context():
    mem = Engram()
    result = mem.recall("anything at all")
    assert result.context == ""
    assert result.facts == []
    assert result.episodes == []


def test_recall_includes_episodes():
    mem = Engram()
    _seed(mem)
    result = mem.recall("what language does the user like to program in")
    assert result.episodes  # at least one raw episode surfaced
    assert any("Python" in e.text for e in result.episodes)


def test_recall_touches_retrieved_episodes():
    mem = Engram()
    _seed(mem)
    before = sum(e.access_count for e in mem.store.all())
    mem.recall("where does the user live")
    after = sum(e.access_count for e in mem.store.all())
    assert after > before  # retrieval recorded usage
