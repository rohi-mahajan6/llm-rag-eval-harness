"""Eval metrics for one answer and for a whole run, and the threshold gate.

Every metric is a score compared with a threshold, not an exact match against a stored
answer: a model can phrase a correct answer many ways, and an exact match would fail on
wording while missing real regressions such as a wrong amount.
"""

import re

# Answer words that are not checked against the context: function words a model adds
# when it rephrases ("you", "can", "per") say nothing about whether a fact is grounded.
STOPWORDS = frozenset("""
a an and any are as at be been but by can could do does for from had has have how i if in
into is it its may might more most must my no not of on once one only or our out over per
please same so such than that the their them then there these they this to up us was we
were what when where which while who will with within would you your yours also each other
about after before both all just yes here
""".split())

# Share of an answer's content words that must appear in the retrieved chunks for the
# answer to count as grounded. 1.0 would fail any answer that adds a connecting word the
# docs do not use ("charged" for "costs"); 0.75 still fails answers that are mostly
# words from outside the context. Any number not in the context fails grounding outright.
GROUNDING_MIN_SUPPORT = 0.75

# An in-scope item passes when at least this share of its key facts is in the answer.
FACT_RECALL_ITEM_PASS = 0.5

CITATION = re.compile(r"\[([a-z0-9]+(?:-[a-z0-9]+)*)\]")
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
WORD = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")


def normalize(text):
    """Lowercase, one space between words, and no thousands separators ("$1,500" -> "$1500")."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    return " ".join(text.split())


def strip_citations(text):
    return CITATION.sub(" ", text)


def contains_fact(answer, fact):
    return normalize(fact) in normalize(answer)


def fact_recall(answer, key_facts):
    """(share of key facts found in the answer, facts not found)."""
    if not key_facts:
        return 1.0, []
    missing = [f for f in key_facts if not contains_fact(answer, f)]
    return (len(key_facts) - len(missing)) / len(key_facts), missing


def _numbers(text):
    return {n.rstrip(".,") for n in NUMBER.findall(normalize(text))}


def _stem(word):
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def content_words(text):
    words = WORD.findall(normalize(strip_citations(text)))
    return [_stem(w) for w in words if w not in STOPWORDS and (len(w) >= 3 or w[0].isdigit())]


def grounding(answer, context_texts):
    """(support, unsupported numbers): support is the share of the answer's content words
    that appear in the context; unsupported numbers are numbers in the answer that are
    not in the context."""
    context = " ".join(context_texts)
    words = content_words(answer)
    context_words = set(content_words(context))
    support = sum(1 for w in words if w in context_words) / len(words) if words else 0.0
    unsupported = sorted(_numbers(strip_citations(answer)) - _numbers(context))
    return support, unsupported


def is_grounded(answer, context_texts):
    support, unsupported = grounding(answer, context_texts)
    return support >= GROUNDING_MIN_SUPPORT and not unsupported


def format_problems(answer, cited_from, context_texts):
    """Problems with the shape of an answer: empty, a link not in the context, or a
    [doc-id] citation of a document that was not retrieved."""
    problems = []
    if not answer.strip():
        problems.append("empty answer")
    context = " ".join(context_texts).lower()
    for url in URL.findall(answer):
        if url.lower() not in context:
            problems.append(f"link not in the context: {url}")
    for doc_id in CITATION.findall(answer):
        if doc_id not in cited_from:
            problems.append(f"cites a document that was not retrieved: [{doc_id}]")
    return problems


def percentile(values, p):
    """Nearest-rank percentile; p in (0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * p // 100))
    return ordered[int(rank) - 1]


def score_item(item, answer, refused, source_doc_ids, context_texts, schema_errors, latency_ms):
    """Score one golden item. `item` is a dict from golden.yaml."""
    in_scope = not item.get("out_of_scope")
    problems = list(schema_errors) + format_problems(answer, set(source_doc_ids), context_texts)
    result = {
        "id": item["id"],
        "question": item["question"],
        "kind": "in_scope" if in_scope else item["out_of_scope"],
        "answer": answer,
        "refused": refused,
        "sources": source_doc_ids,
        "latency_ms": latency_ms,
        "format_ok": not problems,
        "format_problems": problems,
        "retrieval_hit": None,
        "fact_recall": None,
        "facts_missing": [],
        "grounding_support": None,
        "unsupported_numbers": [],
        "grounded": None,
        "refusal_correct": refused == (not in_scope),
    }
    if in_scope:
        result["retrieval_hit"] = bool(set(item["expected_sources"]) & set(source_doc_ids))
        recall, missing = fact_recall(answer, item["key_facts"])
        result["fact_recall"], result["facts_missing"] = round(recall, 4), missing
        if not refused:
            support, unsupported = grounding(answer, context_texts)
            result["grounding_support"] = round(support, 4)
            result["unsupported_numbers"] = unsupported
            result["grounded"] = support >= GROUNDING_MIN_SUPPORT and not unsupported
        result["passed"] = (result["retrieval_hit"] and not refused and result["grounded"]
                            and recall >= FACT_RECALL_ITEM_PASS and result["format_ok"])
    else:
        result["passed"] = refused and result["format_ok"]
    result["passed"] = bool(result["passed"])
    return result


def summarize(results):
    in_scope = [r for r in results if r["kind"] == "in_scope"]
    out_scope = [r for r in results if r["kind"] != "in_scope"]
    answered = [r for r in in_scope if not r["refused"]]
    latencies = [r["latency_ms"] for r in results]

    def share(rows, pred):
        return round(sum(1 for r in rows if pred(r)) / len(rows), 4) if rows else 0.0

    return {
        "items": len(results),
        "in_scope": len(in_scope),
        "out_of_scope": len(out_scope),
        "items_passed": sum(1 for r in results if r["passed"]),
        "retrieval_hit_rate": share(in_scope, lambda r: r["retrieval_hit"]),
        "fact_recall": round(sum(r["fact_recall"] for r in in_scope) / len(in_scope), 4) if in_scope else 0.0,
        "grounded_rate": share(answered, lambda r: r["grounded"]),
        "refusal_accuracy": share(out_scope, lambda r: r["refused"]),
        "false_refusal_rate": share(in_scope, lambda r: r["refused"]),
        "format_pass_rate": share(results, lambda r: r["format_ok"]),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_max_ms": max(latencies) if latencies else None,
    }


def gate(summary, thresholds):
    """Compare the summary with thresholds like {"fact_recall": {"min": 0.8}}.
    Returns (passed, checks). A run with 0 items never passes."""
    checks = [{"metric": "items", "value": summary["items"], "op": ">=", "limit": 1,
               "passed": summary["items"] >= 1}]
    for metric, rule in thresholds.items():
        if metric not in summary:
            raise ValueError(f"unknown metric in thresholds: {metric}")
        value = summary[metric]
        for op, limit in rule.items():
            if op == "min":
                ok = value is not None and value >= limit
                checks.append({"metric": metric, "value": value, "op": ">=", "limit": limit, "passed": ok})
            elif op == "max":
                ok = value is not None and value <= limit
                checks.append({"metric": metric, "value": value, "op": "<=", "limit": limit, "passed": ok})
            else:
                raise ValueError(f"{metric}: unknown rule {op!r}, use min or max")
    return all(c["passed"] for c in checks), checks
