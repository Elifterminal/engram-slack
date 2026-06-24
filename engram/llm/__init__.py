"""LLM cognition layer for Engram.

Exposes the provider interface and the offline stub. Swap in a real model by
implementing :class:`LLMProvider` (e.g. ``QwenProvider``) and passing it to the
:class:`engram.memory.Engram` facade — nothing else changes.
"""

from engram.llm.local_provider import LocalProvider
from engram.llm.provider import ExtractedFact, LLMProvider, StubLLM

__all__ = ["ExtractedFact", "LLMProvider", "StubLLM", "LocalProvider"]
