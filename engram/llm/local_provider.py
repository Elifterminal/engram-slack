"""LocalProvider — cognition backed by a LOCAL Ollama model. No external API.

This is the no-AI-API-compliant production backend. It implements the same
:class:`~engram.llm.provider.LLMProvider` interface as ``StubLLM`` but routes
the three cognition steps (fact extraction, salience scoring, rerank) through a
small instruction-tuned model served by **Ollama on 127.0.0.1:11434**. Nothing
here ever leaves the box: the only network call is an HTTP POST to localhost.

Design constraints that shaped this module:

* **Canonical predicate vocabulary.** The KG keys facts by ``(subject,
  predicate)`` slots and the recall layer renders them through a fixed phrase
  table (``lives_in``, ``works_at``, ``allergic_to``, ``favorite_language`` …).
  A free-form LLM will happily emit ``location`` or ``lives in`` or ``city`` for
  the same slot, which would break slot invalidation (Tokyo → Berlin) and
  rendering. So we hand the model the exact vocabulary, few-shot it, and then
  **normalise** whatever it returns back onto the canonical set. Anything we
  can't map is dropped rather than polluting the graph.

* **Graceful fallback.** Local 1-3B models are flaky JSON emitters. Every method
  degrades to the deterministic :class:`StubLLM` on a timeout, connection error,
  or unparseable response — so Engram never hard-fails because the model burped.
  ``rerank`` in particular just uses the stub's lexical overlap, which is fast,
  cheap, and good enough; spending a model call per recall isn't worth it.

* **JSON mode.** We pass Ollama ``format: "json"`` for extraction/salience so the
  model is constrained to emit a JSON object, and we still parse defensively.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Optional

from engram.llm.provider import ExtractedFact, LLMProvider, StubLLM

DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5:3b"

# The closed set of predicates Engram's KG + recall renderer understand. The
# model is told to use only these; everything we get back is forced onto them.
CANONICAL_PREDICATES = frozenset(
    {
        "name",
        "lives_in",
        "works_at",
        "job_title",
        "has_pet",
        "pet_name",
        "allergic_to",
        "prefers",
        "favorite_language",
        "favorite_color",
        "likes",
        "dislikes",
        "uses",
        "goal",
    }
)

# Aliases a model is likely to invent → the canonical slot. Lowercased,
# whitespace/hyphen-normalised on lookup.
_PREDICATE_ALIASES: dict[str, str] = {
    "is_named": "name",
    "named": "name",
    "called": "name",
    "full_name": "name",
    "location": "lives_in",
    "lives": "lives_in",
    "live_in": "lives_in",
    "city": "lives_in",
    "based_in": "lives_in",
    "located_in": "lives_in",
    "moved_to": "lives_in",
    "resides_in": "lives_in",
    "home": "lives_in",
    "employer": "works_at",
    "works_for": "works_at",
    "company": "works_at",
    "work": "works_at",
    "occupation": "job_title",
    "role": "job_title",
    "title": "job_title",
    "profession": "job_title",
    "allergy": "allergic_to",
    "allergic": "allergic_to",
    "preference": "prefers",
    "prefer": "prefers",
    "favorite_programming_language": "favorite_language",
    "favourite_language": "favorite_language",
    "programming_language": "favorite_language",
    "favorite_colour": "favorite_color",
    "favourite_color": "favorite_color",
    "favourite_colour": "favorite_color",
    "color": "favorite_color",
    "like": "likes",
    "loves": "likes",
    "enjoys": "likes",
    "dislike": "dislikes",
    "hates": "dislikes",
    "pet": "has_pet",
    "pet_named": "pet_name",
    "dog_name": "pet_name",
    "cat_name": "pet_name",
    "uses_tool": "uses",
    "tool": "uses",
    "wants": "goal",
    "want": "goal",
    "wants_to": "goal",
    "objective": "goal",
}

_EXTRACTION_SYSTEM = (
    "You extract durable facts about the USER from a single chat message. "
    "Return JSON only, no prose. The user is the first person ('I', 'my', "
    "'me'). Only extract facts the user states about THEMSELVES. Ignore "
    "greetings, small talk, and questions.\n\n"
    "Output schema: {\"facts\": [{\"predicate\": <str>, \"object\": <str>, "
    "\"negated\": <bool>}]}\n\n"
    "Use ONLY these predicates (pick the closest match):\n"
    "  name            - the user's name\n"
    "  lives_in        - city/place the user lives now\n"
    "  works_at        - employer / organization\n"
    "  job_title       - role or profession\n"
    "  allergic_to     - an allergy\n"
    "  favorite_language - favorite programming language\n"
    "  favorite_color  - favorite color\n"
    "  likes           - something the user likes/loves/enjoys\n"
    "  dislikes        - something the user dislikes/hates\n"
    "  prefers         - a stated preference\n"
    "  uses            - a tool/tech the user uses\n"
    "  has_pet         - kind of pet (dog, cat, ...)\n"
    "  pet_name        - the pet's name\n"
    "  goal            - something the user wants to do\n\n"
    "Set negated=true when the user says they NO LONGER do/have something "
    "(e.g. 'I no longer live in Tokyo' -> {predicate:'lives_in', "
    "object:'Tokyo', negated:true}). When a message both negates an old value "
    "and states a new one ('I moved from Tokyo to Berlin'), emit BOTH: the "
    "negated old fact and the new positive fact.\n\n"
    "object must be a short noun phrase, lowercase, no trailing punctuation."
)

_EXTRACTION_FEWSHOT = [
    (
        "Hey! My name is Bobby.",
        {"facts": [{"predicate": "name", "object": "bobby", "negated": False}]},
    ),
    (
        "I work at Anthropic as a research engineer.",
        {
            "facts": [
                {"predicate": "works_at", "object": "anthropic", "negated": False},
                {
                    "predicate": "job_title",
                    "object": "research engineer",
                    "negated": False,
                },
            ]
        },
    ),
    (
        "Quick update: I no longer live in Tokyo, I moved to Berlin.",
        {
            "facts": [
                {"predicate": "lives_in", "object": "tokyo", "negated": True},
                {"predicate": "lives_in", "object": "berlin", "negated": False},
            ]
        },
    ),
    (
        "thanks, talk later!",
        {"facts": []},
    ),
]

_SALIENCE_SYSTEM = (
    "Rate how worth remembering this user message is for long-term memory, on "
    "a 0.0 to 1.0 scale. Stable personal facts, preferences, identity, and "
    "important context score high (0.7-1.0). Greetings, acknowledgements, and "
    "small talk score low (0.0-0.2). Return JSON only: {\"salience\": <float>}."
)


class LocalProvider(LLMProvider):
    """Cognition via a local Ollama model. No external/cloud API, no card.

    Falls back to :class:`StubLLM` on any model/transport failure so the memory
    loop is never blocked by a flaky local model.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: float = 60.0,
        rerank_with_model: bool = False,
    ) -> None:
        self._model = model
        self._host = host.rstrip("/")
        self._timeout = timeout
        # Reranking every recall through a 3B model is slow and barely beats
        # lexical overlap for short candidate lists, so it's off by default.
        self._rerank_with_model = rerank_with_model
        self._fallback = StubLLM()

    def name(self) -> str:
        return f"local:{self._model}"

    # --- public interface -------------------------------------------------- #

    def extract_facts(
        self, text: str, *, speaker: str = "user"
    ) -> list[ExtractedFact]:
        prompt = self._build_extraction_prompt(text)
        raw = self._generate(_EXTRACTION_SYSTEM, prompt, json_mode=True)
        if raw is None:
            return self._fallback.extract_facts(text, speaker=speaker)

        parsed = self._parse_facts(raw, speaker)
        if parsed is None:
            # Unparseable -> don't trust it; deterministic stub is safer.
            return self._fallback.extract_facts(text, speaker=speaker)
        return parsed

    def score_salience(self, text: str) -> float:
        if not text.strip():
            return 0.0
        # Small local models are unreliable salience raters — qwen2.5:3b often
        # collapses everything to 0.0 in JSON mode, which would let the
        # forgetting loop prune genuine facts. So we BLEND: take the max of the
        # model's score and the deterministic stub's lexical/fact-based score.
        # The stub guarantees fact-bearing utterances stay above the prune
        # floor; the model can only push salience *up* for content the stub
        # underrates. This keeps recall correct while still using the model.
        stub_score = self._fallback.score_salience(text)
        prompt = f'Message: "{text}"\nReturn {{"salience": <float 0..1>}}.'
        raw = self._generate(_SALIENCE_SYSTEM, prompt, json_mode=True)
        model_score = self._parse_salience(raw) if raw is not None else None
        if model_score is None:
            return stub_score
        return max(stub_score, model_score)

    def rerank(self, query: str, candidates: list[str], *, top_k: int) -> list[int]:
        # Lexical overlap is fast, deterministic, and competitive for the short
        # candidate lists Engram produces. Only hit the model if asked to.
        if not self._rerank_with_model:
            return self._fallback.rerank(query, candidates, top_k=top_k)
        order = self._rerank_via_model(query, candidates, top_k)
        if order is None:
            return self._fallback.rerank(query, candidates, top_k=top_k)
        return order

    # --- prompt construction ---------------------------------------------- #

    def _build_extraction_prompt(self, text: str) -> str:
        lines = ["Here are examples:"]
        for msg, out in _EXTRACTION_FEWSHOT:
            lines.append(f'Message: "{msg}"')
            lines.append(json.dumps(out, separators=(",", ":")))
        lines.append("")
        lines.append("Now extract from this message:")
        lines.append(f'Message: "{text}"')
        return "\n".join(lines)

    # --- response parsing -------------------------------------------------- #

    def _parse_facts(
        self, raw: str, speaker: str
    ) -> Optional[list[ExtractedFact]]:
        obj = _loads_object(raw)
        if obj is None:
            return None
        items = obj.get("facts")
        if items is None and isinstance(obj, dict):
            # Some models drop the wrapper and return a bare list under no key,
            # or the object itself looks like a single fact.
            if "predicate" in obj:
                items = [obj]
            else:
                items = []
        if not isinstance(items, list):
            return None

        facts: list[ExtractedFact] = []
        seen: set[tuple[str, str, bool]] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            predicate = _canonical_predicate(item.get("predicate"))
            if predicate is None:
                continue
            obj_val = _clean_object(item.get("object"))
            if not obj_val:
                continue
            negated = bool(item.get("negated", False))
            ident = (predicate, obj_val, negated)
            if ident in seen:
                continue
            seen.add(ident)
            confidence = _coerce_confidence(item.get("confidence"), default=0.85)
            facts.append(
                ExtractedFact(
                    subject=speaker,
                    predicate=predicate,
                    obj=obj_val,
                    confidence=confidence,
                    negated=negated,
                )
            )
        return facts

    def _parse_salience(self, raw: str) -> Optional[float]:
        obj = _loads_object(raw)
        if obj is None:
            # Maybe the model just returned a bare number.
            num = _first_float(raw)
            return _clamp01(num) if num is not None else None
        for key in ("salience", "score", "value"):
            if key in obj:
                try:
                    return _clamp01(float(obj[key]))
                except (TypeError, ValueError):
                    return None
        return None

    def _rerank_via_model(
        self, query: str, candidates: list[str], top_k: int
    ) -> Optional[list[int]]:
        if not candidates:
            return []
        numbered = "\n".join(f"[{i}] {c}" for i, c in enumerate(candidates))
        system = (
            "Rank the candidate memories by relevance to the query. Return JSON "
            'only: {"order": [<indices, best first>]}. Indices are 0-based.'
        )
        prompt = f'Query: "{query}"\nCandidates:\n{numbered}'
        raw = self._generate(system, prompt, json_mode=True)
        if raw is None:
            return None
        obj = _loads_object(raw)
        if not isinstance(obj, dict):
            return None
        order = obj.get("order")
        if not isinstance(order, list):
            return None
        clean: list[int] = []
        for idx in order:
            try:
                i = int(idx)
            except (TypeError, ValueError):
                continue
            if 0 <= i < len(candidates) and i not in clean:
                clean.append(i)
        # Append any candidates the model forgot, preserving determinism.
        for i in range(len(candidates)):
            if i not in clean:
                clean.append(i)
        return clean[: max(0, top_k)]

    # --- transport --------------------------------------------------------- #

    def _generate(
        self, system: str, prompt: str, *, json_mode: bool
    ) -> Optional[str]:
        """POST to the local Ollama /api/generate endpoint. Returns text or None.

        None signals "couldn't get a usable response" — the caller then falls
        back to the deterministic stub. Never raises.
        """
        payload: dict[str, Any] = {
            "model": self._model,
            "system": system,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 512},
        }
        if json_mode:
            payload["format"] = "json"

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._host}/api/generate",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                body = resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError):
            return None
        except Exception:  # noqa: BLE001 - never let the memory loop die here
            return None

        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            return None
        text = obj.get("response")
        if not isinstance(text, str) or not text.strip():
            return None
        return text


# --- module-level helpers ------------------------------------------------- #


def _normalise_key(value: str) -> str:
    return re.sub(r"[\s\-]+", "_", value.strip().lower())


def _canonical_predicate(value: Any) -> Optional[str]:
    """Map a model-emitted predicate onto the canonical KG vocabulary."""
    if not isinstance(value, str) or not value.strip():
        return None
    key = _normalise_key(value)
    if key in CANONICAL_PREDICATES:
        return key
    if key in _PREDICATE_ALIASES:
        return _PREDICATE_ALIASES[key]
    return None


_TRAILING_NOISE = frozenset("now today anymore though then again still .".split())


def _clean_object(value: Any) -> str:
    if not isinstance(value, str):
        if value is None:
            return ""
        value = str(value)
    value = value.strip().lower()
    # Keep only the head of a comma list ("tokyo, japan" -> "tokyo"). The KG
    # keys slots by object value, so a consistent, minimal head keeps a later
    # negation ("no longer in Tokyo") matching the original episode term and
    # lets _drop_superseded hide the stale raw statement.
    if "," in value:
        value = value.split(",", 1)[0]
    value = value.strip().strip(".,!?;:'\"")
    parts = [p for p in value.split() if p]
    while parts and parts[-1] in _TRAILING_NOISE:
        parts.pop()
    return " ".join(parts)


def _coerce_confidence(value: Any, *, default: float) -> float:
    try:
        return _clamp01(float(value))
    except (TypeError, ValueError):
        return default


def _loads_object(raw: str) -> Optional[dict]:
    """Parse a JSON object out of a possibly-noisy model response."""
    raw = raw.strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    # Salvage the first {...} block if the model wrapped it in prose/fences.
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _first_float(raw: str) -> Optional[float]:
    match = re.search(r"-?\d*\.?\d+", raw)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))
