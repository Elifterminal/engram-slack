"""Engram MCP server — long-term memory exposed as MCP tools (stdio).

Wraps a single :class:`~engram.memory.Engram` instance and surfaces it as four
Model Context Protocol tools so any MCP client (a Slack agent, Claude Desktop,
the hackathon judge's sandbox) can give an agent durable, cross-session memory:

* ``remember(text, source)`` — consolidate a message into memory (write path).
* ``recall(query)``          — retrieve a compact memory context (read path).
* ``consolidate()``          — run the maintenance/forgetting pass.
* ``forget()``               — same maintenance pass (alias the spec asks for).

Cognition is local-only by default: the server picks its backend from
``ENGRAM_PROVIDER`` (``local`` -> Ollama on 127.0.0.1, ``stub`` -> deterministic
offline). No external/cloud AI API is ever called; no credentials are needed.

Run it::

    ENGRAM_PROVIDER=local .venv/bin/python -m engram.mcp_server

It speaks MCP over stdio, so a client launches it as a subprocess and talks JSON
over stdin/stdout. ``ENGRAM_STORE_PATH`` / ``ENGRAM_GRAPH_PATH`` make the memory
persist to disk across restarts (default: in-memory).
"""

from __future__ import annotations

import os
from typing import Optional

from mcp.server.fastmcp import FastMCP

from engram.llm.provider import LLMProvider
from engram.memory import Engram


def _build_provider() -> Optional[LLMProvider]:
    """Choose the cognition backend from the environment.

    Returns ``None`` to let :class:`Engram` use its deterministic ``StubLLM``
    default, or a :class:`LocalProvider` for local Ollama inference. We never
    construct anything that needs a cloud key — that's a hard project rule.
    """
    choice = os.environ.get("ENGRAM_PROVIDER", "local").lower()
    if choice == "stub":
        return None
    if choice == "local":
        from engram.llm.local_provider import LocalProvider

        model = os.environ.get("ENGRAM_MODEL", "qwen2.5:3b")
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        return LocalProvider(model=model, host=host, timeout=120)
    # Unknown value -> safest default is the offline stub.
    return None


def build_engram() -> Engram:
    """Construct the shared Engram instance from environment configuration."""
    return Engram(
        provider=_build_provider(),
        store_path=os.environ.get("ENGRAM_STORE_PATH", ":memory:"),
        graph_path=os.environ.get("ENGRAM_GRAPH_PATH", ":memory:"),
    )


# Module-level singletons so the tool functions share one memory instance.
mcp = FastMCP("engram-memory")
_engram: Optional[Engram] = None


def get_memory() -> Engram:
    """Lazily build (once) and return the process-wide Engram instance."""
    global _engram
    if _engram is None:
        _engram = build_engram()
    return _engram


@mcp.tool()
def remember(text: str, source: str = "user") -> str:
    """Store a message in long-term memory.

    Consolidates one utterance: scores its salience, stores the raw episode,
    extracts structured facts and updates the knowledge graph (superseding
    stale beliefs and applying negations). Use this for every message worth
    remembering — channel posts, decisions, stated preferences.

    Args:
        text: The message / utterance to remember.
        source: Who said it (speaker label), e.g. a Slack user id. Default "user".

    Returns:
        A short human-readable summary of what was consolidated.
    """
    text = (text or "").strip()
    if not text:
        return "Nothing to remember: empty text."

    result = get_memory().observe(text, speaker=source or "user")
    if result is None:
        return "Skipped: message scored as pure filler (not stored)."

    facts = ", ".join(
        f"{f.subject} {f.predicate} {f.obj}" for f in result.facts_added
    )
    parts = [f"Remembered (salience {result.salience:.2f})."]
    if result.facts_added:
        parts.append(f"Facts: {facts}.")
    if result.facts_invalidated:
        parts.append(f"Superseded {result.facts_invalidated} prior fact(s).")
    return " ".join(parts)


@mcp.tool()
def recall(query: str) -> str:
    """Retrieve relevant long-term memory for a question.

    Returns a compact, prompt-ready context block assembled from the knowledge
    graph (current facts) plus the most relevant past statements. This is what
    lets an agent answer "what did we decide about X?" or "what does <person>
    prefer?" from consolidated memory rather than recent scrollback.

    Args:
        query: The question / current user turn to recall memory for.

    Returns:
        A memory-context block, or a note that nothing relevant was found.
    """
    query = (query or "").strip()
    if not query:
        return "No query provided."

    result = get_memory().recall(query)
    if not result.context:
        return "No relevant memory found."
    return result.context


@mcp.tool()
def consolidate() -> str:
    """Run the memory maintenance / forgetting pass.

    Prunes low-salience, stale episodes and tidies the store so memory stays
    compact over time. Call this between sessions or on a schedule.

    Returns:
        A summary of what the maintenance pass did.
    """
    report = get_memory().maintain()
    return _format_report(report)


@mcp.tool()
def forget() -> str:
    """Alias for the maintenance/forgetting pass (see ``consolidate``).

    Provided because the tool spec names both; both run Engram's single
    forgetting loop, which is what actually drops low-value memories.

    Returns:
        A summary of what was forgotten.
    """
    report = get_memory().maintain()
    return _format_report(report)


def _format_report(report) -> str:
    """Render a ForgetReport into a one-line human summary, defensively."""
    bits: list[str] = []
    for attr, label in (
        ("episodes_decayed", "episodes decayed"),
        ("episodes_pruned", "episodes pruned"),
        ("facts_deduped", "facts deduped"),
        ("facts_promoted", "facts promoted"),
    ):
        value = getattr(report, attr, None)
        if value:
            bits.append(f"{value} {label}")
    if not bits:
        return "Maintenance pass complete: nothing to forget."
    return "Maintenance pass complete: " + ", ".join(bits) + "."


def main() -> None:
    # Build memory eagerly so a misconfiguration fails fast at startup, before
    # the stdio loop swallows it.
    get_memory()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
