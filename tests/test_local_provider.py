"""Tests for LocalProvider — the Ollama-backed cognition layer.

Two layers of coverage:

* **Offline / deterministic** — the parsing, predicate-normalisation and
  graceful-fallback logic, exercised by stubbing ``_generate`` so no network is
  touched. These run everywhere and are the bulk of the suite.
* **Live (opt-in)** — a single end-to-end extraction against a real local
  Ollama server, skipped automatically when one isn't reachable so CI / offline
  runs stay green.
"""

from __future__ import annotations

import json
import urllib.request

import pytest

from engram.llm.local_provider import (
    LocalProvider,
    _canonical_predicate,
    _clean_object,
)
from engram.llm.provider import ExtractedFact, LLMProvider


def _provider(monkeypatch, response: str | None) -> LocalProvider:
    """A LocalProvider whose model call returns a fixed ``response`` (or None)."""
    p = LocalProvider()
    monkeypatch.setattr(p, "_generate", lambda *a, **k: response)
    return p


# --- interface / construction -------------------------------------------- #


def test_is_a_provider():
    p = LocalProvider()
    assert isinstance(p, LLMProvider)
    assert p.name().startswith("local:")


# --- predicate normalisation --------------------------------------------- #


def test_canonical_predicate_passthrough():
    assert _canonical_predicate("lives_in") == "lives_in"
    assert _canonical_predicate("works_at") == "works_at"


def test_canonical_predicate_aliases():
    assert _canonical_predicate("location") == "lives_in"
    assert _canonical_predicate("lives in") == "lives_in"  # space-normalised
    assert _canonical_predicate("employer") == "works_at"
    assert _canonical_predicate("favorite-programming-language") == "favorite_language"
    assert _canonical_predicate("hates") == "dislikes"


def test_canonical_predicate_unknown_is_dropped():
    assert _canonical_predicate("vibes") is None
    assert _canonical_predicate("") is None
    assert _canonical_predicate(None) is None


def test_clean_object_takes_comma_head():
    assert _clean_object("Tokyo, Japan") == "tokyo"
    assert _clean_object("  Berlin. ") == "berlin"
    assert _clean_object("research engineer") == "research engineer"


# --- fact extraction parsing --------------------------------------------- #


def test_extract_parses_wrapped_facts(monkeypatch):
    resp = json.dumps(
        {"facts": [{"predicate": "name", "object": "Bobby", "negated": False}]}
    )
    facts = _provider(monkeypatch, resp).extract_facts("My name is Bobby.")
    assert facts == [ExtractedFact("user", "name", "bobby", confidence=0.85)]


def test_extract_normalises_alias_predicate(monkeypatch):
    resp = json.dumps(
        {"facts": [{"predicate": "location", "object": "Tokyo, Japan"}]}
    )
    facts = _provider(monkeypatch, resp).extract_facts("I live in Tokyo, Japan.")
    assert facts == [ExtractedFact("user", "lives_in", "tokyo", confidence=0.85)]


def test_extract_handles_negation(monkeypatch):
    resp = json.dumps(
        {
            "facts": [
                {"predicate": "lives_in", "object": "tokyo", "negated": True},
                {"predicate": "lives_in", "object": "berlin", "negated": False},
            ]
        }
    )
    facts = _provider(monkeypatch, resp).extract_facts("moved")
    negated = {(f.obj, f.negated) for f in facts}
    assert ("tokyo", True) in negated
    assert ("berlin", False) in negated


def test_extract_drops_unknown_predicates(monkeypatch):
    resp = json.dumps(
        {
            "facts": [
                {"predicate": "vibes", "object": "good"},
                {"predicate": "name", "object": "bobby"},
            ]
        }
    )
    facts = _provider(monkeypatch, resp).extract_facts("x")
    assert [f.predicate for f in facts] == ["name"]


def test_extract_salvages_json_from_prose(monkeypatch):
    resp = 'Sure! Here you go: {"facts": [{"predicate": "name", "object": "bobby"}]} done'
    facts = _provider(monkeypatch, resp).extract_facts("x")
    assert facts and facts[0].obj == "bobby"


def test_extract_falls_back_to_stub_on_no_response(monkeypatch):
    # _generate returns None (transport failure) -> deterministic stub answers.
    facts = _provider(monkeypatch, None).extract_facts("My name is Bobby.")
    assert ("name", "bobby") in {(f.predicate, f.obj) for f in facts}


def test_extract_falls_back_to_stub_on_garbage(monkeypatch):
    facts = _provider(monkeypatch, "not json at all").extract_facts(
        "I live in Tokyo."
    )
    assert ("lives_in", "tokyo") in {(f.predicate, f.obj) for f in facts}


# --- salience parsing ----------------------------------------------------- #


def test_salience_parses_object(monkeypatch):
    assert _provider(monkeypatch, '{"salience": 0.9}').score_salience("x") == 0.9


def test_salience_clamps_high(monkeypatch):
    # Model over-1 score clamps to 1.0 (and wins the max-blend with the stub).
    assert _provider(monkeypatch, '{"salience": 5}').score_salience("x") == 1.0


def test_salience_blends_max_with_stub(monkeypatch):
    # A model score below the stub's baseline can't drag salience down: the
    # blend keeps the higher (deterministic) score so real facts survive.
    p = _provider(monkeypatch, '{"salience": -2}')  # clamps to 0.0
    stub_baseline = p._fallback.score_salience("x")
    assert p.score_salience("x") == stub_baseline
    assert stub_baseline > 0.0


def test_salience_empty_text_is_zero():
    assert LocalProvider().score_salience("   ") == 0.0


def test_salience_falls_back_on_no_response(monkeypatch):
    # Stub gives a real fact-bearing utterance positive salience.
    s = _provider(monkeypatch, None).score_salience("My name is Bobby.")
    assert s > 0.0


# --- rerank --------------------------------------------------------------- #


def test_rerank_uses_lexical_fallback_by_default():
    p = LocalProvider()  # rerank_with_model defaults False
    order = p.rerank("python language", ["I like java", "python is my favorite"], top_k=2)
    assert order[0] == 1  # the python candidate ranks first


def test_rerank_via_model(monkeypatch):
    p = LocalProvider(rerank_with_model=True)
    monkeypatch.setattr(p, "_generate", lambda *a, **k: '{"order": [2, 0, 1]}')
    order = p.rerank("q", ["a", "b", "c"], top_k=3)
    assert order == [2, 0, 1]


def test_rerank_model_fills_missing_indices(monkeypatch):
    p = LocalProvider(rerank_with_model=True)
    monkeypatch.setattr(p, "_generate", lambda *a, **k: '{"order": [1]}')
    order = p.rerank("q", ["a", "b", "c"], top_k=3)
    assert set(order) == {0, 1, 2}
    assert order[0] == 1


# --- transport never raises ---------------------------------------------- #


def test_generate_returns_none_on_connection_error(monkeypatch):
    def boom(*a, **k):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    # Whole pipeline must degrade silently to the stub, not raise.
    p = LocalProvider(host="http://127.0.0.1:1", timeout=1)
    facts = p.extract_facts("My name is Bobby.")
    assert ("name", "bobby") in {(f.predicate, f.obj) for f in facts}


# --- live, opt-in --------------------------------------------------------- #


def _ollama_up(host: str = "http://127.0.0.1:11434") -> bool:
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=2):
            return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _ollama_up(), reason="local Ollama server not reachable")
def test_live_extraction_against_real_model():
    p = LocalProvider(model="qwen2.5:3b", timeout=120)
    facts = p.extract_facts("My name is Bobby and I work at Anthropic.")
    pairs = {(f.predicate, f.obj) for f in facts}
    assert ("name", "bobby") in pairs
    assert ("works_at", "anthropic") in pairs
