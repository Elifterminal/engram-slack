"""Lightweight temporal knowledge graph over sqlite.

Facts are stored as subject-predicate-object triples with time-validity:
``valid_from`` (when we learned it) and ``valid_until`` (when it was
superseded; NULL while current). Each fact records the ``source_episode`` it
came from, so memory is auditable — you can always point at the utterance that
produced a belief.

Invalidation is non-destructive: superseding a fact closes the old one
(sets ``valid_until``) and inserts the new one. Nothing is ever deleted by
``invalidate``/``add``, so the graph keeps a full history you can query over
time. This is the "semantic" tier that complements the episodic vector store.
"""

from __future__ import annotations

import re
import sqlite3
import time
import uuid
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Fact:
    """A temporally-scoped triple. Immutable; updates create new rows."""

    id: str
    subject: str
    predicate: str
    obj: str
    confidence: float
    valid_from: float
    valid_until: Optional[float]  # None => currently valid
    source_episode: str

    @property
    def is_current(self) -> bool:
        return self.valid_until is None

    def slot(self) -> tuple[str, str]:
        """The (subject, predicate) slot this fact fills, normalised."""
        return (self.subject.lower().strip(), self.predicate.lower().strip())


class KnowledgeGraph:
    """sqlite-backed temporal triple store.

    ``path=":memory:"`` for ephemeral, a file path to persist. All public
    methods hide sqlite behind a small repository-style surface.
    """

    def __init__(self, path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS facts (
                id             TEXT PRIMARY KEY,
                subject        TEXT NOT NULL,
                predicate      TEXT NOT NULL,
                obj            TEXT NOT NULL,
                confidence     REAL NOT NULL DEFAULT 1.0,
                valid_from     REAL NOT NULL,
                valid_until    REAL,
                source_episode TEXT NOT NULL DEFAULT ''
            )
            """
        )
        # Speeds up the common "current facts for a subject/predicate" query.
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_slot "
            "ON facts (subject, predicate, valid_until)"
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # --- writes ------------------------------------------------------- #

    def add(
        self,
        subject: str,
        predicate: str,
        obj: str,
        *,
        confidence: float = 1.0,
        source_episode: str = "",
        supersede: bool = True,
        timestamp: Optional[float] = None,
    ) -> Fact:
        """Insert a fact. If ``supersede``, close any current fact in the same
        (subject, predicate) slot whose object differs.

        Returns the newly inserted :class:`Fact`. If an identical current fact
        already exists, that existing fact is returned unchanged (idempotent).
        """
        now = time.time() if timestamp is None else timestamp
        subject_n, predicate_n = subject.strip(), predicate.strip()
        obj_n = obj.strip()

        existing = self.current(subject_n, predicate_n)
        for fact in existing:
            if fact.obj.lower() == obj_n.lower():
                return fact  # idempotent: same belief already current
            if supersede:
                self._close(fact.id, now)

        fact_id = uuid.uuid4().hex
        self._conn.execute(
            "INSERT INTO facts (id, subject, predicate, obj, confidence, "
            "valid_from, valid_until, source_episode) VALUES (?,?,?,?,?,?,?,?)",
            (fact_id, subject_n, predicate_n, obj_n, float(confidence),
             now, None, source_episode),
        )
        self._conn.commit()
        return self.get(fact_id)  # type: ignore[return-value]

    def invalidate(
        self,
        subject: str,
        predicate: str,
        *,
        obj: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> int:
        """Close current fact(s) in a slot without inserting a replacement.

        If ``obj`` is given, only the matching fact is closed; otherwise every
        current fact in the slot is closed. Returns the number closed.
        """
        now = time.time() if timestamp is None else timestamp
        closed = 0
        for fact in self.current(subject, predicate):
            if obj is not None and fact.obj.lower() != obj.strip().lower():
                continue
            self._close(fact.id, now)
            closed += 1
        return closed

    def _close(self, fact_id: str, when: float) -> None:
        self._conn.execute(
            "UPDATE facts SET valid_until = ? WHERE id = ? AND valid_until IS NULL",
            (when, fact_id),
        )
        self._conn.commit()

    def delete(self, fact_id: str) -> None:
        """Hard delete (used by dedupe/merge in the forgetting loop)."""
        self._conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        self._conn.commit()

    # --- reads -------------------------------------------------------- #

    def get(self, fact_id: str) -> Optional[Fact]:
        row = self._conn.execute(
            "SELECT * FROM facts WHERE id = ?", (fact_id,)
        ).fetchone()
        return _row_to_fact(row) if row else None

    def current(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
    ) -> list[Fact]:
        """Currently-valid facts, optionally filtered by subject/predicate."""
        clauses = ["valid_until IS NULL"]
        params: list[object] = []
        if subject is not None:
            clauses.append("LOWER(subject) = ?")
            params.append(subject.strip().lower())
        if predicate is not None:
            clauses.append("LOWER(predicate) = ?")
            params.append(predicate.strip().lower())
        rows = self._conn.execute(
            f"SELECT * FROM facts WHERE {' AND '.join(clauses)} "
            "ORDER BY valid_from ASC",
            params,
        ).fetchall()
        return [_row_to_fact(r) for r in rows]

    def history(self, subject: str, predicate: str) -> list[Fact]:
        """Every fact ever recorded for a slot, oldest first (the timeline)."""
        rows = self._conn.execute(
            "SELECT * FROM facts WHERE LOWER(subject) = ? AND LOWER(predicate) = ? "
            "ORDER BY valid_from ASC",
            (subject.strip().lower(), predicate.strip().lower()),
        ).fetchall()
        return [_row_to_fact(r) for r in rows]

    def query(self, text: str, *, limit: int = 10) -> list[Fact]:
        """Keyword query over current facts, ranked by (stemmed) term overlap.

        The recall layer uses this as the KG-side retrieval; it's deliberately
        simple and provider-free so it runs offline. We stem tokens crudely and
        split predicate underscores so a query like "where do I live" matches a
        ``lives_in`` fact even though the surface forms differ.
        """
        terms = {_stem(t) for t in _tokens(text) if len(t) > 1}
        scored: list[tuple[int, Fact]] = []
        for fact in self.current():
            # Expand the predicate's underscores into separate words.
            words = _tokens(f"{fact.subject} {fact.predicate} {fact.obj}")
            words += fact.predicate.lower().split("_")
            hay = {_stem(w) for w in words}
            overlap = len(terms & hay)
            if overlap:
                scored.append((overlap, fact))
        scored.sort(key=lambda pair: (-pair[0], pair[1].valid_from))
        return [f for _, f in scored[:limit]]

    def all_current(self) -> list[Fact]:
        return self.current()

    def all_history(self) -> list[Fact]:
        """Every fact ever recorded (current + superseded). Used by forgetting."""
        rows = self._conn.execute("SELECT * FROM facts").fetchall()
        return [_row_to_fact(r) for r in rows]

    def set_confidence(self, fact_id: str, value: float) -> None:
        """Update a fact's confidence in place (used when promoting beliefs)."""
        self._conn.execute(
            "UPDATE facts SET confidence = ? WHERE id = ?", (float(value), fact_id)
        )
        self._conn.commit()

    def count(self, *, current_only: bool = True) -> int:
        sql = "SELECT COUNT(*) FROM facts"
        if current_only:
            sql += " WHERE valid_until IS NULL"
        return int(self._conn.execute(sql).fetchone()[0])


def _row_to_fact(row: sqlite3.Row) -> Fact:
    return Fact(
        id=row["id"],
        subject=row["subject"],
        predicate=row["predicate"],
        obj=row["obj"],
        confidence=row["confidence"],
        valid_from=row["valid_from"],
        valid_until=row["valid_until"],
        source_episode=row["source_episode"],
    )


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9'+#\-]+", text.lower())


def _stem(token: str) -> str:
    """Crude suffix stripping so 'lives'/'live'/'living' collapse together.

    Not a real stemmer — just enough to bridge query vs. predicate surface
    forms for the offline keyword match.
    """
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    # Collapse simple plurals/3rd-person: "lives"->"live", "dogs"->"dog".
    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        return token[:-1]
    return token
