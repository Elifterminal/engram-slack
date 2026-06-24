# Engram for Slack

**A Slack agent with real long-term memory.** Engram is a drop-in memory layer
that lets a Slack bot remember people, projects, decisions, and preferences
across conversations and channels — and, crucially, keep its memory *correct*
when the team changes its mind. Cognition runs on a **local model** (Ollama),
the engine is exposed as an **MCP server**, and no message ever leaves the box.

Built for the Slack Agent Builder Challenge — track **"Agent for Organizations"**.

---

## The problem

Most Slack bots are stateless. Each message starts from a blank slate, so the
bot can't answer "what did we decide about the launch?" unless the answer
happens to be a few lines up in the scrollback. The usual fix — naive RAG —
dumps every message into a vector index and retrieves the top-k by similarity.
That has two failure modes that matter for a *team* bot:

1. **It only grows.** The index never forgets, so noise accumulates and recall
   quality degrades over time.
2. **It can't handle contradiction.** If someone says "we'll ship Friday" on
   Monday and "actually, let's push to Monday" on Thursday, both sentences sit
   in the index with similar embeddings. Ask the bot when you're shipping and
   it'll cheerfully retrieve *both* — it has no notion that the second statement
   *superseded* the first.

A team's memory isn't a pile of sentences. It's a set of **current beliefs**
with a history. Engram models it that way.

---

## What Engram is

A two-tier, self-maintaining memory engine with a maintenance loop on top:

1. **Episodic vector store** — raw messages, embedded and searchable, each
   tagged with a salience score and usage stats (`engram/store/`).
2. **Temporal knowledge graph** — durable facts as
   `subject -predicate-> object` triples with `valid_from` / `valid_until`, so a
   belief can be **superseded** without losing its history. Every fact points
   back to the episode it came from (`engram/graph/kg.py`).

On top of those sit three paths:

- **Consolidate** (write) — score a message's salience, store the episode,
  extract structured facts, and update the graph, invalidating any stale fact
  in the same slot (`engram/consolidate.py`).
- **Recall** (read) — hybrid retrieval (KG current facts + relevant episodes),
  reranked into a compact, prompt-ready context block (`engram/recall.py`).
- **Forget** (maintain) — decay, prune, dedupe, and promote, so memory stays
  compact instead of growing forever (`engram/forget.py`).

All "cognition" (fact extraction, salience, rerank) goes through one swappable
[`LLMProvider`](engram/llm/provider.py) interface, so the same engine runs
offline against a deterministic stub for tests and live against a local Ollama
model in production — with nothing else changing.

### The differentiator: contradiction handling

This is what separates Engram from a vector dump. Facts are keyed by a
`(subject, predicate)` slot. When a new fact lands in a slot that already has a
value, the old one gets `valid_until` stamped — it's **superseded**, not
deleted. Recall returns only the *current* belief, but the history is still
queryable.

```
Mon  "We'll ship the API on Friday."   -> ship_date(API) = Friday      [valid]
Thu  "Let's push the launch to Monday." -> ship_date(API) = Monday      [valid]
                                            ship_date(API) = Friday  [superseded]

@engram when are we shipping the API?
-> "Monday."   (not "Friday and Monday")
```

A naive-RAG bot can't do this. That superseding behaviour is the whole point.

---

## Architecture

```mermaid
flowchart TB
    subgraph slack["Slack workspace"]
        msg["Channel + DM messages"]
        mention["@engram &lt;question&gt;"]
    end

    subgraph bot["slack_app.py — Bolt, Socket Mode"]
        ingest["ingest handler"]
        answer["answer handler"]
    end

    subgraph engram["Engram engine"]
        consolidate["consolidate (write)"]
        recall["recall (read)"]
        forget["forget (maintain)"]
        vstore[("Vector store\nepisodes + salience")]
        kg[("Temporal KG\nfacts w/ valid_from/until")]
    end

    mcp["MCP server\nremember · recall · consolidate · forget"]
    ollama["Local model\nOllama / qwen2.5:3b\n127.0.0.1 — no cloud"]

    msg --> ingest --> consolidate
    mention --> answer --> recall
    consolidate --> vstore
    consolidate --> kg
    recall --> vstore
    recall --> kg
    forget --> vstore
    forget --> kg
    answer --> ollama
    consolidate -. "fact extraction / salience" .-> ollama
    mcp --> consolidate
    mcp --> recall
    mcp --> forget
    answer -->|reply in-thread| slack
```

Two ways into the engine:

- **In-process** — `slack_app.py` imports `engram.memory.Engram` directly. High
  volume ingest with no IPC overhead.
- **Via MCP** — `engram/mcp_server.py` exposes the same engine as four MCP tools
  over stdio, so *any* MCP client (a Slack agent, Claude Desktop, the judge's
  sandbox) can give an agent durable memory. This is the track's MCP-integration
  requirement, satisfied for real rather than bolted on.

---

## MCP server

`engram/mcp_server.py` is a stdio MCP server exposing four tools:

| Tool | What it does |
|---|---|
| `remember(text, source)` | Consolidate a message into memory (write path). |
| `recall(query)` | Retrieve a compact memory-context block (read path). |
| `consolidate()` | Run the maintenance / forgetting pass. |
| `forget()` | Alias for the maintenance pass (the spec names both). |

Run it:

```bash
ENGRAM_PROVIDER=local \
ENGRAM_STORE_PATH=~/.engram/store.db \
ENGRAM_GRAPH_PATH=~/.engram/graph.db \
  .venv/bin/python -m engram.mcp_server
```

`ENGRAM_PROVIDER=stub` runs fully offline with the deterministic backend (handy
for the judge's sandbox if Ollama isn't installed). File paths make memory
persist across restarts; the default is in-memory.

---

## The Slack bot

`slack_app.py` is a [slack-bolt](https://slack.dev/bolt-python/) app over
**Socket Mode** — no public URL, works from any box behind NAT. Two flows:

- **Ingest** — every human message in a channel the bot is in (and every DM) is
  fed to `Engram.observe(text, speaker=<user>)`. Bot messages, edits, and
  joins/leaves are skipped.
- **Answer** — an `@engram <question>` mention runs `Engram.recall(query)` and
  phrases the recalled context into a concise reply via the **local model**,
  posted in-thread. A DM that looks like a question is answered directly.

Cognition is **100% local**: a small Ollama model (`qwen2.5:3b`) on
`127.0.0.1:11434`. No cloud AI API, no API key, no card. The only network calls
the bot makes are to Slack (over Socket Mode) and to localhost Ollama.

---

## Quickstart

You need: Python 3.10+, [Ollama](https://ollama.com), and (for the live bot) a
free Slack dev workspace.

```bash
# 1. Install
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# 2. Prove the engine works — fully offline, no Ollama, no Slack, no key
.venv/bin/python -m pytest -q          # 71 tests
.venv/bin/python -m eval.run_eval      # cross-session proof: 100% vs 0% baseline
.venv/bin/python -m demo.walkthrough   # CLI demo + memory inspector dump
```

The eval plays a two-session scenario: in session 1 the user states facts and a
mid-stream correction (Tokyo -> Berlin); in session 2 they ask questions
answerable only by remembering session 1. A **memoryless baseline scores 0%**;
**Engram scores 100%**, including answering "Berlin" (not the stale "Tokyo")
thanks to KG supersession.

### Run the local model

```bash
ollama pull qwen2.5:3b
ollama serve            # if not already running
```

### Run the Slack bot

1. Create a free Slack workspace and a Slack app (api.slack.com/apps -> "From
   scratch"). Turn **Socket Mode ON** and generate an app-level token
   (`xapp-…`, scope `connections:write`).
2. Bot token scopes (OAuth & Permissions): `channels:history`, `channels:read`,
   `chat:write`, `app_mentions:read`, `users:read`. Install to workspace to get
   the bot token (`xoxb-…`).
3. Subscribe to bot events `message.channels` and `app_mention`.
4. Configure tokens **via environment** (never hardcoded):

```bash
cp env.example .env     # then fill in SLACK_BOT_TOKEN and SLACK_APP_TOKEN
export $(grep -v '^#' .env | xargs)
.venv/bin/python slack_app.py
```

Then in Slack: state some decisions in a channel, change one of them, and ask
`@engram` what was decided. It answers from consolidated memory — and reflects
the *latest* decision, not the superseded one.

---

## Project layout

```
engram/                  # the memory engine (the reusable part)
  memory.py              #   Engram facade — the drop-in surface
  consolidate.py         #   write path
  recall.py              #   read path
  forget.py              #   maintenance / forgetting loop
  graph/kg.py            #   temporal knowledge graph (sqlite)
  store/                 #   vector store + embedder (sqlite + numpy)
  llm/provider.py        #   LLMProvider interface + offline StubLLM
  llm/local_provider.py  #   local Ollama backend (no cloud API)
  mcp_server.py          #   MCP server: remember/recall/consolidate/forget
slack_app.py             # the Slack bot (Bolt, Socket Mode)
eval/                    # cross-session proof (100% vs 0% baseline)
demo/                    # CLI walkthrough + memory inspector
tests/                   # 71 tests, all offline
```

## Design notes

- All public records are frozen dataclasses (immutable); updates produce new
  copies. Stores persist to sqlite or run in-memory.
- The salience signal from a small local model is weak (it tends toward 0), so
  `LocalProvider` blends `max(model, stub)` to keep real facts above the
  forgetting floor — documented in `engram/llm/local_provider.py`.
- Every cognition call degrades gracefully to the deterministic stub on a
  timeout or unparseable response, so the bot never hard-fails because the
  model burped.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Bobby Kersh.
