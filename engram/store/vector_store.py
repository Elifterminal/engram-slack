"""Local episodic/semantic vector store backed by sqlite + numpy cosine.

Each stored item is an *episode*: a raw piece of conversation (one turn, or a
small window) plus metadata — who said it, when, a salience score, and an
access counter used by the forgetting loop. Vectors are persisted as blobs in
sqlite so the store survives restarts; similarity search is a straightforward
numpy cosine over the (small) in-process matrix, which is plenty for an
agent's personal memory and keeps the dependency surface tiny.

The store is storage only. It does not decide what to keep — that's
:mod:`engram.consolidate` and :mod:`engram.forget`. Following the repository
pattern, it exposes add / get / search / all / update_salience / delete /
touch and hides sqlite entirely.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from engram.store.embedder import Embedder, HashingEmbedder


@dataclass(frozen=True)
class Episode:
    """One stored memory. Immutable; updates produce new copies."""

    id: str
    text: str
    speaker: str
    created_at: float
    salience: float
    access_count: int = 0
    last_access: float = 0.0
    session_id: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchHit:
    """An episode plus its similarity score for a given query."""

    episode: Episode
    score: float


class VectorStore:
    """sqlite-backed vector store with numpy cosine search.

    Pass ``path=":memory:"`` for an ephemeral store (tests), or a file path to
    persist. An :class:`Embedder` is injected so the embedding model is
    swappable; the default is the offline hashing embedder.
    """

    def __init__(
        self,
        path: str = ":memory:",
        embedder: Optional[Embedder] = None,
    ) -> None:
        self._embedder = embedder or HashingEmbedder()
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    # --- schema / lifecycle ------------------------------------------- #

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id           TEXT PRIMARY KEY,
                text         TEXT NOT NULL,
                speaker      TEXT NOT NULL,
                created_at   REAL NOT NULL,
                salience     REAL NOT NULL,
                access_count INTEGER NOT NULL DEFAULT 0,
                last_access  REAL NOT NULL DEFAULT 0,
                session_id   TEXT NOT NULL DEFAULT '',
                metadata     TEXT NOT NULL DEFAULT '{}',
                vector       BLOB NOT NULL,
                dim          INTEGER NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # --- writes ------------------------------------------------------- #

    def add(
        self,
        text: str,
        *,
        speaker: str = "user",
        salience: float = 0.5,
        session_id: str = "",
        metadata: Optional[dict[str, object]] = None,
        episode_id: Optional[str] = None,
    ) -> Episode:
        """Embed and persist a new episode; returns the stored record."""
        vec = self._embedder.embed(text).astype(np.float32)
        ep = Episode(
            id=episode_id or uuid.uuid4().hex,
            text=text,
            speaker=speaker,
            created_at=time.time(),
            salience=float(salience),
            access_count=0,
            last_access=0.0,
            session_id=session_id,
            metadata=dict(metadata or {}),
        )
        self._conn.execute(
            """
            INSERT INTO episodes
                (id, text, speaker, created_at, salience, access_count,
                 last_access, session_id, metadata, vector, dim)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ep.id, ep.text, ep.speaker, ep.created_at, ep.salience,
                ep.access_count, ep.last_access, ep.session_id,
                json.dumps(ep.metadata), vec.tobytes(), vec.shape[0],
            ),
        )
        self._conn.commit()
        return ep

    def update_salience(self, episode_id: str, salience: float) -> None:
        self._conn.execute(
            "UPDATE episodes SET salience = ? WHERE id = ?",
            (float(salience), episode_id),
        )
        self._conn.commit()

    def touch(self, episode_id: str) -> None:
        """Record a retrieval: bump access count + timestamp (recency/usage)."""
        self._conn.execute(
            "UPDATE episodes SET access_count = access_count + 1, last_access = ? "
            "WHERE id = ?",
            (time.time(), episode_id),
        )
        self._conn.commit()

    def delete(self, episode_id: str) -> None:
        self._conn.execute("DELETE FROM episodes WHERE id = ?", (episode_id,))
        self._conn.commit()

    # --- reads -------------------------------------------------------- #

    def get(self, episode_id: str) -> Optional[Episode]:
        row = self._conn.execute(
            "SELECT * FROM episodes WHERE id = ?", (episode_id,)
        ).fetchone()
        return _row_to_episode(row) if row else None

    def all(self) -> list[Episode]:
        rows = self._conn.execute(
            "SELECT * FROM episodes ORDER BY created_at ASC"
        ).fetchall()
        return [_row_to_episode(r) for r in rows]

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.0,
        touch: bool = False,
    ) -> list[SearchHit]:
        """Return the ``top_k`` episodes most similar to ``query``.

        Vectors are unit-norm, so the dot product is cosine similarity. If
        ``touch`` is set, retrieved episodes get their access stats bumped
        (used in production recall; off by default so reads stay side-effect
        free in tests).
        """
        rows = self._conn.execute(
            "SELECT id, text, speaker, created_at, salience, access_count, "
            "last_access, session_id, metadata, vector, dim FROM episodes"
        ).fetchall()
        if not rows:
            return []

        qvec = self._embedder.embed(query).astype(np.float32)
        if float(np.linalg.norm(qvec)) == 0:
            return []

        matrix = np.vstack(
            [np.frombuffer(r["vector"], dtype=np.float32) for r in rows]
        )
        scores = matrix @ qvec  # both unit-norm -> cosine

        order = np.argsort(-scores)
        hits: list[SearchHit] = []
        for idx in order:
            score = float(scores[idx])
            if score < min_score:
                continue
            hits.append(SearchHit(_row_to_episode(rows[idx]), score))
            if len(hits) >= top_k:
                break

        if touch:
            for hit in hits:
                self.touch(hit.episode.id)
        return hits


def _row_to_episode(row: sqlite3.Row) -> Episode:
    return Episode(
        id=row["id"],
        text=row["text"],
        speaker=row["speaker"],
        created_at=row["created_at"],
        salience=row["salience"],
        access_count=row["access_count"],
        last_access=row["last_access"],
        session_id=row["session_id"],
        metadata=json.loads(row["metadata"]),
    )
