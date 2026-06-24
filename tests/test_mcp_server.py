"""End-to-end test of the Engram MCP server over stdio.

Launches the server as a real subprocess (``python -m engram.mcp_server``),
connects with the MCP client SDK, and drives the four tools through a full
cross-session memory flow. Uses the deterministic ``stub`` backend so the test
is fast and needs no model; a separate opt-in test exercises the local model.
"""

from __future__ import annotations

import os
import sys

import pytest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _server_params(provider: str = "stub") -> StdioServerParameters:
    env = dict(os.environ)
    env["ENGRAM_PROVIDER"] = provider
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "engram.mcp_server"],
        env=env,
    )


async def _call_text(session: ClientSession, name: str, args: dict) -> str:
    result = await session.call_tool(name, args)
    return "\n".join(
        block.text for block in result.content if getattr(block, "type", None) == "text"
    )


async def test_server_lists_four_tools():
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            assert {"remember", "recall", "consolidate", "forget"} <= names


async def test_remember_then_recall_cross_session():
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # Session 1: state facts + a correction.
            await _call_text(session, "remember", {"text": "My name is Bobby."})
            await _call_text(session, "remember", {"text": "I live in Tokyo."})
            await _call_text(
                session, "remember", {"text": "I work at Anthropic."}
            )
            await _call_text(
                session,
                "remember",
                {"text": "I no longer live in Tokyo, I moved to Berlin."},
            )

            await _call_text(session, "consolidate", {})

            # Session 2: recall must reflect the correction.
            name_ctx = await _call_text(session, "recall", {"query": "what is my name?"})
            assert "bobby" in name_ctx.lower()

            loc_ctx = await _call_text(session, "recall", {"query": "where do I live?"})
            assert "berlin" in loc_ctx.lower()
            assert "tokyo" not in loc_ctx.lower()

            work_ctx = await _call_text(session, "recall", {"query": "where do I work?"})
            assert "anthropic" in work_ctx.lower()


async def test_remember_reports_facts_and_recall_empty_query():
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            out = await _call_text(
                session, "remember", {"text": "My favorite language is Python."}
            )
            assert "remembered" in out.lower()

            empty = await _call_text(session, "recall", {"query": ""})
            assert "no query" in empty.lower()

            forget_out = await _call_text(session, "forget", {})
            assert "maintenance pass complete" in forget_out.lower()
