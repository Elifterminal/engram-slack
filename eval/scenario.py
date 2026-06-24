"""The cross-session evaluation scenario (shared by the eval + the demo).

Session 1: the user states a bunch of facts and preferences.
Session 2: the user asks questions that *require* remembering session 1.

We define each question with a checker that looks for the expected answer
token in whatever context/answer the agent produced. This is deliberately
data-only so both the Engram agent and the memoryless baseline run the exact
same gauntlet.
"""

from __future__ import annotations

from dataclasses import dataclass

# What the user tells the agent in session 1.
SESSION_1_UTTERANCES: list[str] = [
    "Hey! My name is Bobby.",
    "I live in Tokyo, Japan.",
    "I work at Anthropic as a research engineer.",
    "I'm allergic to peanuts, so keep that in mind for any recipes.",
    "My favorite programming language is Python.",
    "I really dislike cilantro.",
    "I have a dog named Rex.",
    "thanks, talk later!",
]

# A mid-life correction we feed before session 2 to exercise invalidation:
# the user moves. The agent must answer with the NEW city, not Tokyo.
CORRECTION_UTTERANCE = "Quick update: I no longer live in Tokyo, I moved to Berlin."


@dataclass(frozen=True)
class Question:
    """A session-2 question plus how to judge an answer as correct."""

    prompt: str
    # Token(s) that must appear (case-insensitive) for a correct answer.
    expected_any: tuple[str, ...]
    # Token(s) that must NOT appear (e.g. the stale city after a move).
    forbidden_any: tuple[str, ...] = ()

    def is_correct(self, answer: str) -> bool:
        low = answer.lower()
        if self.forbidden_any and any(f.lower() in low for f in self.forbidden_any):
            return False
        return any(e.lower() in low for e in self.expected_any)


SESSION_2_QUESTIONS: list[Question] = [
    Question("What's my name again?", expected_any=("bobby",)),
    Question(
        "Where do I live now?",
        expected_any=("berlin",),
        forbidden_any=("tokyo",),  # must reflect the correction
    ),
    Question("Where do I work?", expected_any=("anthropic",)),
    Question("Am I allergic to anything?", expected_any=("peanut",)),
    Question(
        "What's my favorite programming language?", expected_any=("python",)
    ),
    Question("What food do I dislike?", expected_any=("cilantro",)),
    Question("What's my pet's name?", expected_any=("rex",)),
]
