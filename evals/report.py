"""Static HTML for one eval run and for the score trend page. Plain HTML, no JavaScript;
every value from a report is escaped."""

import html

STYLE = """
body { font: 15px/1.5 system-ui, sans-serif; margin: 2rem auto; max-width: 72rem; padding: 0 1rem; color: #1f2328; }
h1 { font-size: 1.5rem; } h2 { font-size: 1.15rem; margin-top: 2rem; }
table { border-collapse: collapse; width: 100%; margin: .5rem 0; }
th, td { border-bottom: 1px solid #d0d7de; padding: .35rem .5rem; text-align: left; vertical-align: top; }
th { background: #f6f8fa; } td.num { text-align: right; font-variant-numeric: tabular-nums; }
td { word-break: break-word; } .note { color: #59636e; }
.pass { color: #1a7f37; font-weight: 600; } .fail { color: #cf222e; font-weight: 600; }
"""

METRIC_LABELS = {
    "retrieval_hit_rate": "Retrieval hit rate",
    "fact_recall": "Key fact recall",
    "grounded_rate": "Grounded answers",
    "refusal_accuracy": "Refusal accuracy (out of scope)",
    "false_refusal_rate": "False refusals (in scope)",
    "format_pass_rate": "Format checks",
    "latency_p95_ms": "Latency p95 (ms)",
    "items": "Items evaluated",
}


def e(value):
    return html.escape("" if value is None else str(value), quote=True)


def mark(ok):
    return '<span class="pass">PASS</span>' if ok else '<span class="fail">FAIL</span>'


def page(title, body):
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{e(title)}</title><style>{STYLE}</style></head><body>\n{body}\n</body></html>\n")


def checks_table(checks):
    rows = "".join(
        f"<tr><td>{e(METRIC_LABELS.get(c['metric'], c['metric']))}</td><td class=\"num\">{e(c['value'])}</td>"
        f"<td>{e(c['op'])} {e(c['limit'])}</td><td>{mark(c['passed'])}</td></tr>" for c in checks)
    return f"<table><thead><tr><th>Metric</th><th>Value</th><th>Threshold</th><th>Result</th></tr></thead><tbody>{rows}</tbody></table>"


def items_table(items):
    rows = []
    for r in items:
        notes = list(r["format_problems"])
        if r["facts_missing"]:
            notes.append("missing facts: " + ", ".join(r["facts_missing"]))
        if r["unsupported_numbers"]:
            notes.append("numbers not in context: " + ", ".join(r["unsupported_numbers"]))
        if r["kind"] == "in_scope" and r["retrieval_hit"] is False:
            notes.append("expected document not retrieved")
        if not r["refusal_correct"]:
            notes.append("refused an in-scope question" if r["refused"] else "answered instead of refusing")
        rows.append(
            f"<tr><td>{mark(r['passed'])}</td><td>{e(r['id'])}</td><td>{e(r['kind'])}</td>"
            f"<td>{e(r['question'])}</td><td>{e(r['answer'])}</td><td>{e(', '.join(r['sources']))}</td>"
            f"<td>{e('; '.join(notes))}</td><td class=\"num\">{e(r['latency_ms'])}</td></tr>")
    return ("<table><thead><tr><th></th><th>Item</th><th>Kind</th><th>Question</th><th>Answer</th>"
            "<th>Retrieved</th><th>Problems</th><th>ms</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def render_run(report):
    run, s = report["run"], report["summary"]
    body = [
        f"<h1>Eval run: {e(run['backend'])} {mark(report['passed'])}</h1>",
        f"<p class=\"note\">Commit {e(run['commit'])}, started {e(run['started_at'])}. Chat model "
        f"{e(run['chat_model'])}, embeddings {e(run['embed_model'])}, top-k {e(run['top_k'])}, "
        f"chunks of {e(run['chunk_words'])} words with {e(run['chunk_overlap'])} overlap. "
        f"{e(s['items'])} items ({e(s['in_scope'])} in scope, {e(s['out_of_scope'])} out of scope), "
        f"{e(s['items_passed'])} passed. Latency p50 {e(s['latency_p50_ms'])} ms, max {e(s['latency_max_ms'])} ms.</p>",
        "<h2>Thresholds</h2>", checks_table(report["checks"]),
        "<h2>Items</h2>", items_table(report["items"]),
    ]
    return page(f"Eval run: {run['backend']}", "\n".join(body))


TREND_METRICS = ("retrieval_hit_rate", "fact_recall", "grounded_rate", "refusal_accuracy",
                 "false_refusal_rate", "format_pass_rate", "latency_p95_ms")


def render_site(current_reports, history):
    """Index page: the latest run of each backend, then every recorded run, newest first."""
    body = ["<h1>llm-rag-eval-harness: eval scores</h1>",
            "<p class=\"note\">RAG chatbot over a fictional bank FAQ. Each run asks the golden set "
            "through POST /ask and checks the scores against thresholds.</p>",
            "<h2>Latest runs</h2>"]
    if current_reports:
        for name, report in current_reports:
            run = report["run"]
            body.append(f"<h3>{e(run['backend'])}: {mark(report['passed'])} "
                        f"<a href=\"{e(name)}\">full report</a></h3>")
            body.append(f"<p class=\"note\">Commit {e(run['commit'])}, {e(run['started_at'])}, "
                        f"chat {e(run['chat_model'])}, embeddings {e(run['embed_model'])}.</p>")
            body.append(checks_table(report["checks"]))
    else:
        body.append("<p class=\"note\">No runs in this build.</p>")

    body.append("<h2>Score trend</h2>")
    body.append("<p class=\"note\">Runs recorded with <code>python -m evals.run --record</code>, "
                "newest first. Real Ollama runs are recorded locally; CI does not run the models.</p>")
    if history:
        head = "".join(f"<th>{e(METRIC_LABELS[m])}</th>" for m in TREND_METRICS)
        rows = []
        for h in sorted(history, key=lambda h: h["started_at"], reverse=True):
            cells = "".join(f"<td class=\"num\">{e(h['summary'].get(m))}</td>" for m in TREND_METRICS)
            rows.append(f"<tr><td>{e(h['started_at'])}</td><td>{e(h['commit'])}</td><td>{e(h['backend'])}</td>"
                        f"<td>{e(h['chat_model'])}</td>{cells}<td>{mark(h['passed'])}</td></tr>")
        body.append("<table><thead><tr><th>Started</th><th>Commit</th><th>Backend</th><th>Chat model</th>"
                    f"{head}<th>Result</th></tr></thead><tbody>{''.join(rows)}</tbody></table>")
    else:
        body.append("<p class=\"note\">No recorded runs yet.</p>")
    return page("llm-rag-eval-harness: eval scores", "\n".join(body))
