# Engram

A drop-in, self-maintaining **long-term memory layer** for AI agents.

Most "agent memory" is a naive vector dump that only ever grows. Engram is two
tiers with an active maintenance loop on top:

1. **Episodic/semantic vector store** — raw conversation turns, embedded and
   searchable, each tagged with a salience score and usage stats.
2. **Temporal knowledge graph** — durable facts as `subject -predicate-> object`
   triples with `valid_from` / `valid_until`, so beliefs can be **superseded**
   without losing history. Every fact points back to the episode it came from.

On top of those: a **consolidation** write path, a **hybrid recall** read path,
and a **forgetting** loop (decay, dedupe, merge, promote) — the real
differentiator versus plain RAG.

All "cognition" (fact extraction, salience, rerank) goes through one swappable
[`LLMProvider`](llm/provider.py) interface. The whole system runs and is tested
**offline against a deterministic stub** — no external API calls anywhere. Drop
in a `QwenProvider` later and nothing else changes.

## Install / run (offline, no API key)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q          # 45 tests
.venv/bin/python -m eval.run_eval      # cross-session proof: 100% vs 0% baseline
.venv/bin/python -m demo.walkthrough   # CLI demo + memory inspector dump
```

## API

```python
from engram import Engram

mem = Engram()                                  # offline stub by default

# Write path: consolidate conversation turns as they happen.
mem.observe("My name is Bobby and I live in Tokyo.", session_id="s1")
mem.observe("Actually I moved to Berlin.",          session_id="s1")

# Read path: get a compact memory-context block to inject into a prompt.
print(mem.recall("Where do I live now?").context)
# [Known facts about the user]
# - User lives in berlin            <- KG is authoritative; stale "Tokyo" suppressed

# Maintenance: run between sessions (decay/dedupe/merge/promote).
mem.maintain()
```

### Core objects

| Object | Role |
|---|---|
| `Engram` (`memory.py`) | Facade wiring everything together — the drop-in surface. |
| `LLMProvider` / `StubLLM` (`llm/provider.py`) | Cognition interface + offline stub. |
| `Embedder` / `HashingEmbedder` (`store/embedder.py`) | Swappable embeddings; offline hashing default. |
| `VectorStore` (`store/vector_store.py`) | sqlite + numpy-cosine episodic store. |
| `KnowledgeGraph` (`graph/kg.py`) | sqlite temporal triple store (add/query/invalidate/history). |
| `Consolidator` (`consolidate.py`) | Episode → salience + KG facts + stored episode. |
| `Recaller` (`recall.py`) | Hybrid retrieve (vector + KG) → LLM rerank → context block. |
| `Forgetter` (`forget.py`) | Decay, prune, dedupe, promote episodic → semantic. |

All public records are frozen dataclasses (immutable); updates produce new
copies. Stores persist to sqlite (`store_path` / `graph_path`) or run in-memory.

## Swapping in Qwen

The only place an external API is ever touched is
[`llm/qwen_provider.py`](llm/qwen_provider.py), which is intentionally left
unwired (its methods raise until you fill in the three calls). To go live:

1. `pip install openai` (DashScope is OpenAI-compatible).
2. Implement `extract_facts`, `score_salience`, `rerank` in `QwenProvider`
   (keep the JSON contracts identical to `StubLLM`'s outputs).
3. Construct Engram with it:

   ```python
   from engram import Engram
   from engram.llm.qwen_provider import QwenProvider

   mem = Engram(provider=QwenProvider(api_key=os.environ["DASHSCOPE_API_KEY"]))
   ```

Nothing in the store, graph, consolidation, recall, or forgetting code changes.
The same eval/tests can then be pointed at the real model to compare quality.

## What the eval proves

`eval/run_eval.py` plays a two-session scenario: in session 1 the user states
facts/preferences (including a mid-stream correction that moves them from Tokyo
to Berlin); in session 2 they ask questions answerable only by remembering
session 1. A **memoryless baseline scores 0%**; the **Engram agent scores 100%**,
including correctly answering "Berlin" (not the stale "Tokyo") thanks to KG
invalidation. The eval is also wrapped as pytest (`tests/test_eval.py`).
