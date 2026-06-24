"""Two agents under test: a memoryless baseline and an Engram-backed agent.

Both share the same toy "answerer". The answerer models the realistic claim
behind Engram: *a competent LLM answers a question correctly when the needed
fact is in its context, and cannot when it isn't.* So an agent's answer is
simply the memory context it was able to assemble for the question — the
scenario's checkers then look for the expected token in that context.

This keeps the eval honest and provider-free: it measures **retrieval**, which
is exactly what Engram is responsible for. Swapping in a real Qwen model would
replace ``answer()`` with an actual generation call over the same context; the
Engram agent would still win because the baseline's context is empty.
"""

from __future__ import annotations

from engram.memory import Engram


class MemorylessAgent:
    """No long-term memory. Each session starts blank; session-1 facts are gone.

    It can only answer from whatever is said *within the current question*,
    which for cross-session recall questions is nothing.
    """

    name = "memoryless-baseline"

    def __init__(self) -> None:
        self._within_session_context = ""

    def observe(self, text: str, *, session_id: str = "") -> None:
        # A real chatbot keeps the running session in its context window, but
        # nothing persists across sessions. We model that by discarding history
        # whenever a new session starts.
        pass

    def start_session(self, session_id: str) -> None:
        self._within_session_context = ""

    def answer(self, question: str) -> str:
        # No memory to draw on -> empty context -> cannot answer recall questions.
        return self._within_session_context


class EngramAgent:
    """Agent wired to Engram for persistent, cross-session memory."""

    name = "engram-agent"

    def __init__(self, **engram_kwargs) -> None:
        self.memory = Engram(**engram_kwargs)

    def observe(self, text: str, *, session_id: str = "") -> None:
        self.memory.observe(text, session_id=session_id)

    def start_session(self, session_id: str) -> None:
        # Persistent memory survives session boundaries; nothing to reset.
        pass

    def maintain(self) -> None:
        self.memory.maintain()

    def answer(self, question: str) -> str:
        # Assemble the memory context Engram recalls for this question. A real
        # LLM would generate over this; here the context *is* the evidence.
        return self.memory.recall(question).context
