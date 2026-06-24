"""Scripted cross-session evaluation: does Engram actually help?

Run::

    .venv/bin/python -m eval.run_eval

It plays the same two-session scenario against two agents:

* a **memoryless baseline** (forgets everything between sessions), and
* the **Engram-backed agent** (persistent two-tier memory).

In session 1 the user states facts/preferences (plus a mid-stream correction
that moves them from Tokyo to Berlin). In session 2 the user asks questions
that can only be answered by remembering session 1. We score each agent and
print a clear pass/fail. The eval *asserts* that Engram beats the baseline and
clears a score threshold, so it doubles as an integration test.
"""

from __future__ import annotations

import os
import sys

from eval.agents import EngramAgent, MemorylessAgent


def _build_provider():
    """Pick the cognition backend from ENGRAM_PROVIDER (default: stub).

    ``stub``  -> deterministic offline StubLLM (no model needed).
    ``local`` -> LocalProvider over Ollama (set ENGRAM_MODEL to override the
                 model, default qwen2.5:3b). Requires a local Ollama server.
    """
    choice = os.environ.get("ENGRAM_PROVIDER", "stub").lower()
    if choice == "local":
        from engram.llm.local_provider import LocalProvider

        model = os.environ.get("ENGRAM_MODEL", "qwen2.5:3b")
        return LocalProvider(model=model, timeout=120)
    return None  # Engram defaults to StubLLM
from eval.scenario import (
    CORRECTION_UTTERANCE,
    SESSION_1_UTTERANCES,
    SESSION_2_QUESTIONS,
    Question,
)

PASS_THRESHOLD = 0.85  # Engram must answer at least this fraction correctly.


def run_session_1(agent) -> None:
    agent.start_session("session-1")
    for utterance in SESSION_1_UTTERANCES:
        agent.observe(utterance, session_id="session-1")
    # The correction lands later in session 1 (tests invalidation).
    agent.observe(CORRECTION_UTTERANCE, session_id="session-1")


def run_session_2(agent) -> tuple[int, list[tuple[Question, str, bool]]]:
    agent.start_session("session-2")
    results: list[tuple[Question, str, bool]] = []
    correct = 0
    for q in SESSION_2_QUESTIONS:
        answer = agent.answer(q.prompt)
        ok = q.is_correct(answer)
        correct += int(ok)
        results.append((q, answer, ok))
    return correct, results


def evaluate(agent) -> tuple[float, list]:
    run_session_1(agent)
    # Engram runs its maintenance loop between sessions, like in production.
    if hasattr(agent, "maintain"):
        agent.maintain()
    correct, results = run_session_2(agent)
    return correct / len(SESSION_2_QUESTIONS), results


def _print_results(title: str, score: float, results: list) -> None:
    print(f"\n=== {title} ===")
    print(f"score: {score:.0%} ({sum(r[2] for r in results)}/{len(results)})")
    for q, answer, ok in results:
        mark = "PASS" if ok else "FAIL"
        snippet = " | ".join(answer.split("\n"))[:90] if answer else "(no memory)"
        print(f"  [{mark}] Q: {q.prompt}")
        print(f"         recalled: {snippet}")


def main() -> int:
    print("Engram cross-session memory evaluation")
    print("=" * 50)
    print(f"Session 1: {len(SESSION_1_UTTERANCES)} utterances + 1 correction")
    print(f"Session 2: {len(SESSION_2_QUESTIONS)} recall questions")

    baseline = MemorylessAgent()
    base_score, base_results = evaluate(baseline)
    _print_results("Memoryless baseline", base_score, base_results)

    provider = _build_provider()
    provider_name = provider.name() if provider is not None else "stub"
    print(f"\nEngram provider: {provider_name}")
    engram = EngramAgent(provider=provider) if provider is not None else EngramAgent()
    eng_score, eng_results = evaluate(engram)
    _print_results(f"Engram agent ({provider_name})", eng_score, eng_results)

    print("\n" + "=" * 50)
    print("SUMMARY")
    print(f"  baseline : {base_score:.0%}")
    print(f"  engram   : {eng_score:.0%}")
    print(f"  uplift   : +{(eng_score - base_score):.0%}")

    passed = eng_score >= PASS_THRESHOLD and eng_score > base_score
    verdict = "PASS" if passed else "FAIL"
    print(f"\n  VERDICT: {verdict} "
          f"(engram >= {PASS_THRESHOLD:.0%} and beats baseline)")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
