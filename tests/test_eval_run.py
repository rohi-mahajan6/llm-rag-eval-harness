import json
from pathlib import Path

import pytest
import yaml

from evals import run
from evals.offline import ExtractiveChat, HashEmbedder
from evals.report import render_run, render_site
from evals.site import build
from rag.corpus import load_documents
from rag.prompt import REFUSAL, build_prompt
from rag.store import Retrieved

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "evals" / "golden.yaml"
THRESHOLDS = ROOT / "evals" / "thresholds.yaml"


# --- golden set ------------------------------------------------------------------------------

def test_golden_set_has_about_30_items_with_both_kinds():
    items = run.load_golden(GOLDEN)

    in_scope = [i for i in items if not i.get("out_of_scope")]
    assert 25 <= len(items) <= 35
    assert len(in_scope) >= 20
    assert {i["out_of_scope"] for i in items if i.get("out_of_scope")} == {"off_topic", "not_in_docs"}


def test_every_key_fact_is_written_in_one_of_its_expected_documents():
    docs = {d.doc_id: d.text for d in load_documents(ROOT / "docs")}
    for item in run.load_golden(GOLDEN):
        for doc_id in item.get("expected_sources", []):
            assert doc_id in docs, f"{item['id']}: unknown doc {doc_id}"
        for fact in item.get("key_facts", []):
            assert any(fact in docs[d] for d in item["expected_sources"]), f"{item['id']}: {fact!r} not in docs"


def test_golden_set_with_duplicate_ids_is_rejected(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text(yaml.safe_dump({"items": [{"id": "a", "question": "q", "out_of_scope": "off_topic"}] * 2}))

    with pytest.raises(ValueError, match="duplicate"):
        run.load_golden(path)


def test_in_scope_item_without_key_facts_is_rejected(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text(yaml.safe_dump({"items": [{"id": "a", "question": "q", "expected_sources": ["x"]}]}))

    with pytest.raises(ValueError, match="key_facts"):
        run.load_golden(path)


def test_thresholds_exist_for_both_backends():
    assert set(yaml.safe_load(THRESHOLDS.read_text())) == {"offline", "ollama"}


# --- offline stand-ins -------------------------------------------------------------------------

def chunk(doc_id, text):
    return Retrieved(f"{doc_id}#0", doc_id, doc_id, text, 0.1)


def test_extractive_stand_in_answers_with_the_best_matching_context_sentence_and_cites_it():
    system, user = build_prompt("How much does an outgoing domestic wire cost?", [
        chunk("transfers-wire", "An outgoing domestic wire costs $25. An incoming wire costs $15."),
        chunk("cards-debit", "The daily ATM withdrawal limit is $500."),
    ])

    assert ExtractiveChat().complete(system, user).startswith("An outgoing domestic wire costs $25. [transfers-wire]")


def test_extractive_stand_in_refuses_with_the_sentence_from_the_prompt_when_nothing_matches():
    system, user = build_prompt("Which stock should I buy?", [chunk("cards-debit", "The daily ATM limit is $500.")])

    assert ExtractiveChat().complete(system, user) == REFUSAL


def test_extractive_stand_in_cannot_refuse_if_the_prompt_loses_the_refusal_sentence():
    _, user = build_prompt("Which stock should I buy?", [])

    assert ExtractiveChat().complete("Answer the question.", user) == "I don't know."


def test_extractive_stand_in_keeps_times_like_3_pm_in_one_sentence():
    system, user = build_prompt("What is the wire cut-off time?",
                                [chunk("transfers-wire", "Wires sent before the 3 p.m. ET cut-off time arrive today.")])

    assert "3 p.m. ET cut-off" in ExtractiveChat().complete(system, user)


def test_hash_embedder_is_deterministic_and_unit_length():
    a, b = HashEmbedder().embed_documents(["wire fee $25", "wire fee $25"])

    assert a == b
    assert abs(sum(x * x for x in a) - 1.0) < 1e-9


# --- runner end to end (offline backend) ------------------------------------------------------

def test_offline_eval_on_the_golden_set_passes_its_thresholds_and_writes_reports(tmp_path, capsys):
    assert run.main(["--backend", "offline", "--out", str(tmp_path)]) == 0

    report = json.loads((tmp_path / "eval-offline.json").read_text())
    assert report["passed"] is True
    assert report["summary"]["items"] == len(run.load_golden(GOLDEN))
    assert (tmp_path / "eval-offline.html").read_text().startswith("<!DOCTYPE html>")
    assert "result: PASS" in capsys.readouterr().out


def test_eval_exits_1_when_a_threshold_is_not_met(tmp_path, capsys):
    strict = tmp_path / "t.yaml"
    strict.write_text(yaml.safe_dump({"offline": {"fact_recall": {"min": 0.99}}}))

    assert run.main(["--backend", "offline", "--thresholds", str(strict), "--out", str(tmp_path)]) == 1
    assert "FAIL  fact_recall" in capsys.readouterr().out


def test_eval_with_an_empty_golden_set_fails(tmp_path):
    empty = tmp_path / "g.yaml"
    empty.write_text("items: []\n")

    assert run.main(["--backend", "offline", "--golden", str(empty), "--out", str(tmp_path)]) == 1


# --- reports -------------------------------------------------------------------------------------

def sample_report(answer="<b>$25</b>"):
    item = {"id": "i<1>", "question": "q?", "kind": "in_scope", "answer": answer, "refused": False,
            "sources": ["transfers-wire"], "latency_ms": 5, "format_ok": True, "format_problems": [],
            "retrieval_hit": True, "fact_recall": 1.0, "facts_missing": [], "grounding_support": 1.0,
            "unsupported_numbers": [], "grounded": True, "refusal_correct": True, "passed": True}
    return {"run": {"backend": "offline", "chat_model": "c", "embed_model": "e", "top_k": 4, "chunk_words": 60,
                    "chunk_overlap": 15, "commit": "abc1234", "started_at": "2026-12-18T00:00:00+00:00"},
            "passed": True, "summary": {"items": 1, "in_scope": 1, "out_of_scope": 0, "items_passed": 1,
                                        "latency_p50_ms": 5, "latency_max_ms": 5},
            "checks": [{"metric": "items", "value": 1, "op": ">=", "limit": 1, "passed": True}], "items": [item]}


def test_run_report_escapes_answers_and_ids_and_has_no_script():
    page = render_run(sample_report("<script>alert(1)</script>"))

    assert "<script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "i&lt;1&gt;" in page
    assert page.isascii()


def test_site_shows_latest_runs_and_history_newest_first(tmp_path):
    reports, out = tmp_path / "reports", tmp_path / "site"
    reports.mkdir()
    (reports / "eval-offline.json").write_text(json.dumps(sample_report()))
    (reports / "eval-offline.html").write_text("x")
    history = tmp_path / "h.jsonl"
    summary = {"fact_recall": 0.9}
    history.write_text("\n".join(json.dumps({"backend": "ollama", "chat_model": "m", "commit": c, "started_at": t,
                                             "passed": True, "summary": summary})
                                 for c, t in [("old1111", "2026-12-01"), ("new2222", "2026-12-10")]) + "\n")

    current, past = build(reports, out, history)

    page = (out / "index.html").read_text()
    assert len(current) == 1 and len(past) == 2
    assert page.index("new2222") < page.index("old1111")
    assert (out / "eval-offline.html").exists() and (out / "eval-offline.json").exists()


def test_site_without_history_says_so():
    assert "No recorded runs yet." in render_site([], [])
