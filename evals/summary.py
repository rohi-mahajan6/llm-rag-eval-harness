"""Write an eval report as Markdown to $GITHUB_STEP_SUMMARY (and stdout).

    python -m evals.summary reports/eval-offline.json

Exits 1 if the report is missing, ran 0 items, or did not pass its thresholds.
"""

import json
import os
import sys
from pathlib import Path

from .report import METRIC_LABELS


def markdown(report):
    run, s = report["run"], report["summary"]
    lines = [
        f"## Eval ({run['backend']}): {'PASS' if report['passed'] else 'FAIL'}",
        "",
        f"{s['items']} golden items ({s['in_scope']} in scope, {s['out_of_scope']} out of scope), "
        f"{s['items_passed']} passed. Chat {run['chat_model']}, embeddings {run['embed_model']}, "
        f"top-k {run['top_k']}, {run['chunk_words']}-word chunks.",
        "",
        "| Metric | Value | Threshold | Result |",
        "|---|---:|---|---|",
    ]
    for c in report["checks"]:
        lines.append(f"| {METRIC_LABELS.get(c['metric'], c['metric'])} | {c['value']} | {c['op']} {c['limit']} | "
                     f"{'PASS' if c['passed'] else 'FAIL'} |")
    failed = [r["id"] for r in report["items"] if not r["passed"]]
    lines += ["", f"Items that failed ({len(failed)}): {', '.join(failed) if failed else 'none'}", ""]
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else Path("reports/eval-offline.json")
    if not path.exists():
        text = f"## Eval: FAIL\n\nNo report at {path}: the eval did not run.\n"
        ok = False
    else:
        report = json.loads(path.read_text(encoding="utf-8"))
        text = markdown(report)
        ok = report["passed"] and report["summary"]["items"] > 0
        if report["summary"]["items"] == 0:
            text += "\nFAIL: 0 items ran. Treated as a failure.\n"
    print(text)
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
