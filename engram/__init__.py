"""Engram — a drop-in long-term memory layer for AI agents.

Two-tier, self-maintaining memory: an episodic/semantic vector store plus a
temporal knowledge graph, with a consolidation/forgetting loop on top. All
"cognition" goes through a swappable :class:`~engram.llm.provider.LLMProvider`
so the engine runs offline against a deterministic stub and later swaps in a
real model (e.g. Qwen) with no other changes.

Quick start::

    from engram import Engram

    mem = Engram()
    mem.observe("My name is Bobby and I live in Tokyo.")
    print(mem.recall("Where does the user live?").context)
"""

from engram.consolidate import ConsolidationResult, Consolidator
from engram.forget import ForgetReport, Forgetter
from engram.graph.kg import Fact, KnowledgeGraph
from engram.llm.provider import ExtractedFact, LLMProvider, StubLLM
from engram.memory import Engram
from engram.recall import RecallResult, Recaller
from engram.store.embedder import Embedder, HashingEmbedder
from engram.store.vector_store import Episode, SearchHit, VectorStore

__all__ = [
    "Engram",
    "LLMProvider",
    "StubLLM",
    "ExtractedFact",
    "VectorStore",
    "Episode",
    "SearchHit",
    "Embedder",
    "HashingEmbedder",
    "KnowledgeGraph",
    "Fact",
    "Consolidator",
    "ConsolidationResult",
    "Recaller",
    "RecallResult",
    "Forgetter",
    "ForgetReport",
]
