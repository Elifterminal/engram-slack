"""Tests for the LLM provider interface and the deterministic stub."""

from engram.llm.provider import ExtractedFact, LLMProvider, StubLLM


def test_stub_is_a_provider():
    assert isinstance(StubLLM(), LLMProvider)
    assert StubLLM().name() == "stub"


def test_extract_name_and_location():
    facts = StubLLM().extract_facts("My name is Bobby and I live in Tokyo.")
    pairs = {(f.predicate, f.obj) for f in facts}
    assert ("name", "bobby") in pairs
    assert ("lives_in", "tokyo") in pairs
    assert all(not f.negated for f in facts)


def test_extract_employer_and_preference():
    facts = StubLLM().extract_facts("I work at Anthropic. My favorite color is blue.")
    pairs = {(f.predicate, f.obj) for f in facts}
    assert ("works_at", "anthropic") in pairs
    assert ("favorite_color", "blue") in pairs


def test_negation_marks_invalidation_not_assertion():
    facts = StubLLM().extract_facts("I no longer use Postgres.")
    uses = [f for f in facts if f.predicate == "uses" and f.obj == "postgres"]
    assert len(uses) == 1
    assert uses[0].negated is True


def test_no_double_count_positive_and_negative():
    # A "no longer use X" must not also produce a positive "uses X".
    facts = StubLLM().extract_facts("I no longer use Postgres, I use sqlite now.")
    by = {(f.predicate, f.obj): f.negated for f in facts}
    assert by[("uses", "postgres")] is True
    assert by[("uses", "sqlite")] is False


def test_salience_high_for_facts_low_for_filler():
    stub = StubLLM()
    assert stub.score_salience("My name is Bobby and I live in Tokyo.") > 0.7
    assert stub.score_salience("hi thanks lol") < 0.15


def test_salience_in_range():
    stub = StubLLM()
    for text in ["", "x", "I love programming", "okay sure", "I work at X corp"]:
        s = stub.score_salience(text)
        assert 0.0 <= s <= 1.0


def test_rerank_orders_by_relevance():
    stub = StubLLM()
    cands = [
        "I love hiking in the mountains",
        "The user lives in Tokyo",
        "My favorite food is pizza",
    ]
    order = stub.rerank("Where does the user live?", cands, top_k=2)
    assert order[0] == 1  # Tokyo line is most relevant
    assert len(order) == 2


def test_rerank_respects_top_k_and_indices_valid():
    stub = StubLLM()
    cands = ["a b c", "d e f", "g h i"]
    order = stub.rerank("a b", cands, top_k=10)
    assert len(order) == 3
    assert sorted(order) == [0, 1, 2]


def test_extracted_fact_key_normalises():
    f = ExtractedFact("User", "Lives_In", "Tokyo")
    assert f.key() == ("user", "lives_in")
