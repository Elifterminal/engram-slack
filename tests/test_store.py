"""Tests for the embedder and the sqlite-backed vector store."""

import numpy as np

from engram.store.embedder import HashingEmbedder, cosine
from engram.store.vector_store import VectorStore


def test_embedder_is_unit_norm_and_deterministic():
    emb = HashingEmbedder(dim=128)
    v1 = emb.embed("the quick brown fox")
    v2 = emb.embed("the quick brown fox")
    assert v1.shape == (128,)
    assert np.allclose(v1, v2)  # deterministic
    assert abs(np.linalg.norm(v1) - 1.0) < 1e-5


def test_embedder_empty_text_is_zero():
    emb = HashingEmbedder()
    assert np.linalg.norm(emb.embed("")) == 0.0


def test_similar_text_scores_higher_than_unrelated():
    emb = HashingEmbedder()
    base = emb.embed("I live in Tokyo Japan")
    similar = emb.embed("Tokyo is where I live")
    unrelated = emb.embed("quantum chromodynamics lattice gauge")
    assert cosine(base, similar) > cosine(base, unrelated)


def test_store_add_and_get_roundtrip():
    store = VectorStore()
    ep = store.add("My name is Bobby", speaker="user", salience=0.9, session_id="s1")
    fetched = store.get(ep.id)
    assert fetched is not None
    assert fetched.text == "My name is Bobby"
    assert fetched.salience == 0.9
    assert fetched.session_id == "s1"
    assert store.count() == 1


def test_store_search_returns_most_similar():
    store = VectorStore()
    store.add("I live in Tokyo")
    store.add("I love eating pizza")
    store.add("My dog is named Rex")
    hits = store.search("Where do I live?", top_k=1)
    assert len(hits) == 1
    assert "Tokyo" in hits[0].episode.text
    assert hits[0].score > 0


def test_search_empty_store_returns_empty():
    assert VectorStore().search("anything") == []


def test_touch_increments_access_count():
    store = VectorStore()
    ep = store.add("hello")
    store.touch(ep.id)
    store.touch(ep.id)
    assert store.get(ep.id).access_count == 2


def test_update_salience_and_delete():
    store = VectorStore()
    ep = store.add("hello", salience=0.5)
    store.update_salience(ep.id, 0.2)
    assert store.get(ep.id).salience == 0.2
    store.delete(ep.id)
    assert store.get(ep.id) is None
    assert store.count() == 0


def test_persistence_across_connections(tmp_path):
    path = str(tmp_path / "store.db")
    s1 = VectorStore(path=path)
    ep = s1.add("persistent memory")
    s1.close()
    s2 = VectorStore(path=path)
    assert s2.get(ep.id).text == "persistent memory"
    # Search still works after reload (vectors persisted as blobs).
    assert s2.search("persistent")[0].episode.id == ep.id
