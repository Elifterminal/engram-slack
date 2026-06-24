"""CLI demo + memory inspector for Engram (offline, stub provider).

A talking-points walkthrough of the whole loop you can run with::

    .venv/bin/python -m demo.walkthrough

It plays the eval scenario, then dumps the "memory inspector" view — the KG
facts (with their source episodes and any superseded history), the episodic
store with salience, and a sample recall context. This is the textual twin of
the planned web inspector UI; swapping in Qwen changes none of it.
"""

from __future__ import annotations

from engram.memory import Engram
from eval.scenario import (
    CORRECTION_UTTERANCE,
    SESSION_1_UTTERANCES,
    SESSION_2_QUESTIONS,
)


def _hr(title: str) -> None:
    print("\n" + title)
    print("-" * len(title))


def main() -> None:
    mem = Engram()

    _hr("SESSION 1 — user talks, Engram consolidates")
    for utterance in SESSION_1_UTTERANCES + [CORRECTION_UTTERANCE]:
        result = mem.observe(utterance, session_id="session-1")
        if result is None:
            continue
        facts = ", ".join(
            f"{f.predicate}={f.obj}" for f in result.facts_added
        ) or "—"
        inval = f" (invalidated {result.facts_invalidated})" if result.facts_invalidated else ""
        print(f'  "{utterance}"')
        print(f"     salience={result.salience:.2f}  facts: {facts}{inval}")

    _hr("MAINTENANCE — decay / dedupe / promote between sessions")
    report = mem.maintain()
    print(f"  decayed={report.episodes_decayed} pruned={report.episodes_pruned} "
          f"deduped={report.facts_deduped} promoted={report.facts_promoted}")

    _hr("MEMORY INSPECTOR — knowledge graph (current facts)")
    for fact in mem.graph.all_current():
        print(f"  {fact.subject} --{fact.predicate}--> {fact.obj}  "
              f"(conf={fact.confidence:.2f}, src={fact.source_episode[:8]})")

    _hr("MEMORY INSPECTOR — superseded beliefs (time-travel)")
    shown = False
    for fact in mem.graph.all_current():
        hist = mem.graph.history(fact.subject, fact.predicate)
        if len(hist) > 1:
            chain = " -> ".join(f"{h.obj}{'*' if h.is_current else ''}" for h in hist)
            print(f"  {fact.subject}.{fact.predicate}: {chain}   (* = current)")
            shown = True
    if not shown:
        print("  (none)")

    _hr("MEMORY INSPECTOR — episodic store (salience)")
    for ep in sorted(mem.store.all(), key=lambda e: -e.salience):
        print(f"  [{ep.salience:.2f}] (x{ep.access_count}) {ep.text}")

    _hr("SESSION 2 — recall in action")
    for q in SESSION_2_QUESTIONS:
        ctx = mem.recall(q.prompt).context
        top = next((ln for ln in ctx.splitlines() if ln.startswith("- ")), "(nothing)")
        verdict = "OK" if q.is_correct(ctx) else "MISS"
        print(f"  Q: {q.prompt}")
        print(f"     [{verdict}] {top}")

    mem.close()


if __name__ == "__main__":
    main()
