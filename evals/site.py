"""Build the GitHub Pages site from the latest eval reports and the recorded history.

    python -m evals.site --reports reports --out site
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from .report import render_site

HERE = Path(__file__).resolve().parent


def load_history(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build(reports_dir, out_dir, history_path):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    current = []
    for report_json in sorted(Path(reports_dir).glob("eval-*.json")):
        report = json.loads(report_json.read_text(encoding="utf-8"))
        html_name = report_json.with_suffix(".html").name
        if (report_json.with_suffix(".html")).exists():
            shutil.copyfile(report_json.with_suffix(".html"), out / html_name)
        shutil.copyfile(report_json, out / report_json.name)
        current.append((html_name, report))
    history = load_history(history_path)
    (out / "index.html").write_text(render_site(current, history), encoding="utf-8")
    return current, history


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evals.site")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--out", default="site")
    parser.add_argument("--history", default=str(HERE / "history.jsonl"))
    args = parser.parse_args(argv)
    current, history = build(args.reports, args.out, args.history)
    print(f"wrote {args.out}/index.html: {len(current)} latest runs, {len(history)} recorded runs")
    if not current:
        print("error: no eval-*.json reports found", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
