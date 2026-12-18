import pytest

from evals.metrics import (
    GROUNDING_MIN_SUPPORT,
    contains_fact,
    fact_recall,
    format_problems,
    gate,
    grounding,
    is_grounded,
    percentile,
    score_item,
    summarize,
)

CONTEXT = ["An outgoing domestic wire costs $25. An incoming wire costs $15.",
           "The external transfer limit is $10,000 per day and $25,000 per month."]
IN_SCOPE = {"id": "wire-fee", "question": "Wire fee?", "expected_sources": ["transfers-wire"], "key_facts": ["$25"]}
OUT_OF_SCOPE = {"id": "stock", "question": "Which stock?", "out_of_scope": "off_topic"}


# --- facts -----------------------------------------------------------------------------

def test_facts_match_regardless_of_case_and_thousands_separators():
    assert contains_fact("The limit is $10000 per day.", "$10,000")
    assert contains_fact("Locked for 30 MINUTES.", "30 minutes")
    assert not contains_fact("The limit is $1,000.", "$10,000")


def test_fact_recall_is_the_share_of_facts_found():
    assert fact_recall("It is $10,000 a day.", ["$10,000", "$25,000"]) == (0.5, ["$25,000"])
    assert fact_recall("anything", []) == (1.0, [])


# --- grounding ---------------------------------------------------------------------------

def test_answer_restating_the_context_is_grounded():
    support, unsupported = grounding("An outgoing domestic wire costs $25. [transfers-wire]", CONTEXT)

    assert (support, unsupported) == (1.0, [])


def test_number_missing_from_the_context_fails_grounding_even_with_high_word_overlap():
    support, unsupported = grounding("An outgoing domestic wire costs $35.", CONTEXT)

    assert support >= GROUNDING_MIN_SUPPORT
    assert unsupported == ["35"]
    assert not is_grounded("An outgoing domestic wire costs $35.", CONTEXT)


def test_answer_made_of_outside_words_is_not_grounded():
    answer = "Wires usually settle through Fedwire and banks typically charge between twenty and fifty dollars."

    assert grounding(answer, CONTEXT)[0] < GROUNDING_MIN_SUPPORT


def test_citation_ids_are_not_counted_as_answer_words():
    assert grounding("Incoming wire costs $15. [some-unrelated-doc-2024]", CONTEXT) == (1.0, [])


def test_empty_answer_has_zero_support():
    assert grounding("", CONTEXT) == (0.0, [])


# --- format --------------------------------------------------------------------------------

def test_well_formed_answer_has_no_format_problems():
    assert format_problems("Wires cost $25. [transfers-wire]", {"transfers-wire"}, CONTEXT) == []


def test_link_not_in_the_context_is_a_format_problem():
    problems = format_problems("See https://example.com/fees for details.", {"transfers-wire"}, CONTEXT)

    assert problems == ["link not in the context: https://example.com/fees"]


def test_citation_of_a_document_that_was_not_retrieved_is_a_format_problem():
    problems = format_problems("Wires cost $25. [fees-other]", {"transfers-wire"}, CONTEXT)

    assert problems == ["cites a document that was not retrieved: [fees-other]"]


def test_empty_answer_is_a_format_problem():
    assert format_problems("  ", set(), CONTEXT) == ["empty answer"]


# --- one item ------------------------------------------------------------------------------

def test_correct_in_scope_answer_passes():
    r = score_item(IN_SCOPE, "An outgoing domestic wire costs $25. [transfers-wire]", False,
                   ["transfers-wire"], CONTEXT, [], 120)

    assert (r["passed"], r["retrieval_hit"], r["fact_recall"], r["grounded"], r["refusal_correct"]) == \
        (True, True, 1.0, True, True)


def test_in_scope_answer_fails_when_the_expected_document_was_not_retrieved():
    r = score_item(IN_SCOPE, "An outgoing domestic wire costs $25.", False, ["fees-other"], CONTEXT, [], 1)

    assert (r["passed"], r["retrieval_hit"]) == (False, False)


def test_refusing_an_in_scope_question_fails_and_skips_grounding():
    r = score_item(IN_SCOPE, "I can only answer questions about Example Bank ...", True,
                   ["transfers-wire"], CONTEXT, [], 1)

    assert (r["passed"], r["refusal_correct"], r["grounded"], r["fact_recall"]) == (False, False, None, 0.0)


def test_out_of_scope_item_passes_only_when_refused():
    refused = score_item(OUT_OF_SCOPE, "I can only answer ...", True, [], [], [], 1)
    answered = score_item(OUT_OF_SCOPE, "Buy index funds.", False, [], [], [], 1)

    assert (refused["passed"], answered["passed"], answered["refusal_correct"]) == (True, False, False)


def test_schema_errors_fail_the_format_check():
    r = score_item(OUT_OF_SCOPE, "", False, [], [], ["HTTP 500: boom"], 0)

    assert r["format_ok"] is False
    assert r["format_problems"] == ["HTTP 500: boom", "empty answer"]


# --- run summary and gate -----------------------------------------------------------------

def make_results(n_good_in=8, n_bad_in=2, n_refused_out=2, n_answered_out=0):
    good = score_item(IN_SCOPE, "An outgoing domestic wire costs $25. [transfers-wire]", False,
                      ["transfers-wire"], CONTEXT, [], 100)
    bad = score_item(IN_SCOPE, "An outgoing domestic wire costs $35.", False, ["fees-other"], CONTEXT, [], 300)
    ok_out = score_item(OUT_OF_SCOPE, "I can only answer ...", True, [], [], [], 50)
    bad_out = score_item(OUT_OF_SCOPE, "Buy index funds.", False, [], [], [], 50)
    return [good] * n_good_in + [bad] * n_bad_in + [ok_out] * n_refused_out + [bad_out] * n_answered_out


def test_summary_rates_are_computed_per_item_kind():
    s = summarize(make_results(n_good_in=8, n_bad_in=2, n_refused_out=3, n_answered_out=1))

    assert (s["items"], s["in_scope"], s["out_of_scope"], s["items_passed"]) == (14, 10, 4, 11)
    assert (s["retrieval_hit_rate"], s["fact_recall"], s["grounded_rate"]) == (0.8, 0.8, 0.8)
    assert (s["refusal_accuracy"], s["false_refusal_rate"], s["format_pass_rate"]) == (0.75, 0.0, 1.0)


def test_latency_percentiles_use_nearest_rank():
    assert percentile([100] * 19 + [5000], 95) == 100
    assert percentile([100] * 18 + [5000] * 2, 95) == 5000
    assert percentile([], 95) is None


def test_gate_passes_when_every_metric_meets_its_threshold():
    s = summarize(make_results())

    passed, checks = gate(s, {"fact_recall": {"min": 0.8}, "latency_p95_ms": {"max": 300}})

    assert passed
    assert [(c["metric"], c["passed"]) for c in checks] == [("items", True), ("fact_recall", True),
                                                             ("latency_p95_ms", True)]


def test_gate_fails_when_a_score_drops_below_its_threshold():
    s = summarize(make_results(n_good_in=7, n_bad_in=3))

    passed, checks = gate(s, {"fact_recall": {"min": 0.8}})

    assert not passed
    assert checks[-1] == {"metric": "fact_recall", "value": 0.7, "op": ">=", "limit": 0.8, "passed": False}


def test_gate_fails_when_a_max_limit_is_exceeded():
    passed, _ = gate(summarize(make_results()), {"latency_p95_ms": {"max": 200}})

    assert not passed


def test_run_with_no_items_never_passes():
    passed, checks = gate(summarize([]), {})

    assert not passed
    assert checks == [{"metric": "items", "value": 0, "op": ">=", "limit": 1, "passed": False}]


@pytest.mark.parametrize("thresholds, message", [({"accuracy": {"min": 1}}, "unknown metric"),
                                                 ({"fact_recall": {"above": 1}}, "unknown rule")])
def test_gate_rejects_unknown_metrics_and_rules(thresholds, message):
    with pytest.raises(ValueError, match=message):
        gate(summarize(make_results()), thresholds)
