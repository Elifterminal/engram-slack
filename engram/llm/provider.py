"""LLM provider interface + a deterministic, no-API stub implementation.

Engram does its "cognition" (fact extraction, salience scoring, recall
reranking, contradiction detection) through a single narrow interface,
:class:`LLMProvider`. Everything in the engine talks to that interface and
never to a concrete model. That keeps the swap trivial: drop in a
``QwenProvider`` subclass later and nothing else in Engram has to change.

The :class:`StubLLM` here is fully deterministic and rule-based. It makes no
network calls of any kind, so the whole system runs and is testable offline.
It is intentionally simple (regex + heuristics), not clever — its only job is
to exercise every code path the real model will later fill.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractedFact:
    """A single subject-predicate-object fact pulled from a piece of text.

    Immutable on purpose — extraction results are values, not mutable state.
    ``confidence`` is in [0, 1]. ``negated`` marks facts that *invalidate* a
    prior fact (e.g. "I no longer use Postgres").
    """

    subject: str
    predicate: str
    obj: str
    confidence: float = 1.0
    negated: bool = False

    def key(self) -> tuple[str, str]:
        """Identity of the *slot* this fact fills (subject + predicate).

        Two facts with the same key are about the same thing; a newer one
        supersedes an older one. Used for dedupe / invalidation.
        """
        return (self.subject.lower().strip(), self.predicate.lower().strip())


class LLMProvider(ABC):
    """Abstract cognition interface. Concrete impls: StubLLM, QwenProvider.

    Implementations must be side-effect free and deterministic enough to test.
    None of these methods may perform work that requires an external API in the
    stub; the real provider obviously may.
    """

    @abstractmethod
    def extract_facts(self, text: str, *, speaker: str = "user") -> list[ExtractedFact]:
        """Extract structured facts from a single utterance / episode."""

    @abstractmethod
    def score_salience(self, text: str) -> float:
        """Return a keep-worthiness score in [0, 1] for an episode."""

    @abstractmethod
    def rerank(self, query: str, candidates: list[str], *, top_k: int) -> list[int]:
        """Rank candidate memory strings by relevance to ``query``.

        Returns indices into ``candidates`` (best first), at most ``top_k``.
        """

    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name, for logging / the inspector UI."""


# --- Stub implementation -------------------------------------------------- #

# First-person predicates we recognise. Each entry maps a regex (matched
# against a lowercased utterance) to a canonical predicate name. The first
# capture group is the object. Order matters: more specific patterns first.
_FACT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("name", re.compile(r"\bmy name is (?:also )?([a-z][\w'\-]*(?: [a-z][\w'\-]*)?)")),
    ("name", re.compile(r"\bi(?:'m| am) called ([a-z][\w'\-]*(?: [a-z][\w'\-]*)?)")),
    ("lives_in", re.compile(r"\bi live in ([a-z][\w'\-]*(?: [a-z][\w'\-]*)?)")),
    ("lives_in", re.compile(r"\bi(?:'m| am) (?:based|located) in ([a-z][\w'\-]*(?: [a-z][\w'\-]*)?)")),
    ("lives_in", re.compile(r"\bi (?:moved|relocated) to ([a-z][\w'\-]*(?: [a-z][\w'\-]*)?)")),
    ("pet_name", re.compile(r"\b(?:dog|cat|pet|bird|rabbit|hamster) (?:is )?(?:named|called) ([a-z][\w'\-]*)")),
    ("works_at", re.compile(r"\bi work (?:at|for) ([a-z][\w'\-&]*(?: [a-z][\w'\-&]*)?)")),
    ("job_title", re.compile(r"\bi(?:'m| am)(?: a| an) ([a-z][\w'\-]*(?: [a-z][\w'\-]*)?)")),
    ("has_pet", re.compile(r"\bi have a (?:pet )?(dog|cat|bird|rabbit|hamster|fish|snake)\b")),
    ("allergic_to", re.compile(r"\bi(?:'m| am) allergic to ([a-z][\w'\-]*(?: [a-z][\w'\-]*)?)")),
    ("prefers", re.compile(r"\bi prefer ([a-z][\w'\-]*(?: [a-z][\w'\-]*)?)")),
    ("favorite_language", re.compile(r"\bmy favou?rite (?:programming )?language is ([a-z][\w'+\-#]*)")),
    ("favorite_color", re.compile(r"\bmy favou?rite colou?r is ([a-z][\w'\-]*)")),
    ("likes", re.compile(r"\bi (?:really )?(?:like|love|enjoy) ([a-z][\w'\-]*(?: [a-z][\w'\-]*)?)")),
    ("dislikes", re.compile(r"\bi (?:really |totally |absolutely )?(?:dislike|hate|can't stand|cannot stand) ([a-z][\w'\-]*(?: [a-z][\w'\-]*)?)")),
    ("uses", re.compile(r"\bi use ([a-z][\w'+\-#]*(?: [a-z][\w'+\-#]*)?)")),
    ("goal", re.compile(r"\bi want to ([a-z][\w'\-]*(?: [a-z][\w'\-]*){0,4})")),
]

# Phrases that flip a fact into a negation / invalidation of a prior one.
_NEGATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("uses", re.compile(r"\bi (?:no longer|don't|do not|stopped) us\w* ([a-z][\w'+\-#]*(?: [a-z][\w'+\-#]*)?)")),
    ("lives_in", re.compile(r"\bi (?:no longer|don't|do not) live in ([a-z][\w'\-]*(?: [a-z][\w'\-]*)?)")),
    ("works_at", re.compile(r"\bi (?:no longer|don't|do not|left) work\w* (?:at|for)? ?([a-z][\w'\-&]*(?: [a-z][\w'\-&]*)?)")),
    ("likes", re.compile(r"\bi (?:no longer|don't|do not) (?:like|love|enjoy) ([a-z][\w'\-]*(?: [a-z][\w'\-]*)?)")),
]

# High-salience signal words: stable, identity / preference bearing content.
_SALIENT_WORDS = frozenset(
    "name live lives work works job allergic allergy prefer prefers favorite "
    "favourite like love hate dislike use uses goal want pet dog cat birthday "
    "remember important always never email phone address".split()
)

# Low-salience signal words: chit-chat / transient.
_FILLER_WORDS = frozenset(
    "hi hello hey thanks thank ok okay sure yes no maybe lol haha "
    "good morning evening night bye goodbye cool nice".split()
)

_STOPWORDS = frozenset(
    "the a an and or but to of in on at for is are was were be been being "
    "i you he she it we they my your his her our their this that what who "
    "do does did have has had with about from as".split()
)


class StubLLM(LLMProvider):
    """Deterministic, offline cognition. No API calls, ever.

    Rule-based fact extraction, lexical salience scoring, and bag-of-words
    overlap reranking. Good enough to make the whole memory loop run and to
    write meaningful tests against; trivially replaced by a real model.
    """

    def name(self) -> str:
        return "stub"

    def extract_facts(self, text: str, *, speaker: str = "user") -> list[ExtractedFact]:
        lowered = text.lower()
        facts: list[ExtractedFact] = []
        seen: set[tuple[str, str, bool]] = set()

        # Negations first so a "no longer uses X" doesn't also get captured as
        # a positive "uses X" by the broader pattern below.
        for predicate, pattern in _NEGATION_PATTERNS:
            for match in pattern.finditer(lowered):
                obj = _clean(match.group(1))
                if not obj:
                    continue
                ident = (predicate, obj, True)
                if ident in seen:
                    continue
                seen.add(ident)
                facts.append(
                    ExtractedFact(speaker, predicate, obj, confidence=0.9, negated=True)
                )

        negated_objs = {(p, o) for (p, o, neg) in seen if neg}

        for predicate, pattern in _FACT_PATTERNS:
            for match in pattern.finditer(lowered):
                obj = _clean(match.group(1))
                if not obj or obj in _STOPWORDS:
                    continue
                if (predicate, obj) in negated_objs:
                    continue  # already captured as a negation
                ident = (predicate, obj, False)
                if ident in seen:
                    continue
                seen.add(ident)
                facts.append(ExtractedFact(speaker, predicate, obj, confidence=0.85))

        return facts

    def score_salience(self, text: str) -> float:
        tokens = _tokenize(text)
        if not tokens:
            return 0.0

        salient = sum(1 for t in tokens if t in _SALIENT_WORDS)
        filler = sum(1 for t in tokens if t in _FILLER_WORDS)

        # Extracting a concrete fact is the strongest salience signal.
        has_fact = bool(self.extract_facts(text))

        score = 0.25  # baseline: any user utterance has some value
        score += min(0.5, 0.18 * salient)
        score += 0.35 if has_fact else 0.0
        score -= min(0.4, 0.2 * filler)

        # Pure filler ("hi", "thanks") should sink near zero.
        if filler and not salient and not has_fact:
            score = min(score, 0.1)

        return _clamp(score)

    def rerank(self, query: str, candidates: list[str], *, top_k: int) -> list[int]:
        q_tokens = _content_tokens(query)
        scored: list[tuple[float, int]] = []
        for i, cand in enumerate(candidates):
            c_tokens = _content_tokens(cand)
            if not c_tokens:
                scored.append((0.0, i))
                continue
            overlap = len(q_tokens & c_tokens)
            # Jaccard-ish: reward overlap, lightly penalise huge candidates.
            denom = len(q_tokens) + 1
            score = overlap / denom
            scored.append((score, i))

        # Stable sort: relevance desc, original order asc for ties.
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [i for _, i in scored[: max(0, top_k)]]


# --- helpers -------------------------------------------------------------- #


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9'+#\-]+", text.lower())


def _content_tokens(text: str) -> set[str]:
    """Tokens minus stopwords — the words that actually carry meaning."""
    return {t for t in _tokenize(text) if t not in _STOPWORDS and len(t) > 1}


# Trailing temporal / filler words the greedy object capture may grab.
_TRAILING_NOISE = _STOPWORDS | frozenset(
    "now today anymore though then again still".split()
)


def _clean(value: str) -> str:
    value = value.strip().strip(".,!?;:'\"")
    # Drop trailing noise words the greedy regex may have grabbed.
    parts = value.split()
    while parts and parts[-1] in _TRAILING_NOISE:
        parts.pop()
    return " ".join(parts)


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))
