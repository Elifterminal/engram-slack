"""Wrap the cross-session eval as a pytest so CI proves the value claim."""

from eval.agents import EngramAgent, MemorylessAgent
from eval.run_eval import PASS_THRESHOLD, evaluate


def test_baseline_cannot_recall_across_sessions():
    score, _ = evaluate(MemorylessAgent())
    assert score == 0.0  # no persistent memory => zero cross-session recall


def test_engram_recalls_across_sessions():
    score, results = evaluate(EngramAgent())
    assert score >= PASS_THRESHOLD
    # Every question should be answerable from recalled memory.
    failed = [q.prompt for q, _, ok in results if not ok]
    assert not failed, f"unanswered: {failed}"


def test_engram_beats_baseline():
    eng, _ = evaluate(EngramAgent())
    base, _ = evaluate(MemorylessAgent())
    assert eng > base
