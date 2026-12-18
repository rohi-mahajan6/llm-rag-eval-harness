"""Run the golden set against /ask and gate the result on score thresholds.

    python -m evals.run --backend ollama            real models, local Ollama
    python -m evals.run --backend offline           deterministic stand-ins (CI)
    python -m evals.run --backend ollama --url http://127.0.0.1:8000   a running server

Without --url the app is built in-process and every question still goes through
POST /ask, so the response schema is checked on each item. Writes
reports/eval-<backend>.json and .html. Exits 1 if any threshold fails or 0 items ran.
"""

import argparse
import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pydantic import ValidationError

from rag.api import AskResponse, create_app
from rag.config import CHUNK_OVERLAP, CHUNK_WORDS, TOP_K, Settings
from rag.corpus import chunk_documents, load_documents
from rag.interfaces import ModelError
from rag.service import RagService
from rag.store import ChunkStore

from . import metrics
from .report import render_run

HERE = Path(__file__).resolve().parent


def load_golden(path):
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["items"]
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("golden set has duplicate ids")
    for item in items:
        if item.get("out_of_scope") not in (None, "off_topic", "not_in_docs"):
            raise ValueError(f"{item['id']}: out_of_scope must be off_topic or not_in_docs")
        if not item.get("out_of_scope") and not (item.get("expected_sources") and item.get("key_facts")):
            raise ValueError(f"{item['id']}: in-scope items need expected_sources and key_facts")
    return items


def load_thresholds(path, backend):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if backend not in data:
        raise ValueError(f"no thresholds for backend {backend!r} in {path}")
    return data[backend]


def build_service(backend, settings):
    store = ChunkStore.in_memory(name=f"eval_{uuid.uuid4().hex[:12]}")
    if backend == "offline":
        from .offline import ExtractiveChat, HashEmbedder
        return RagService(HashEmbedder(), store, ExtractiveChat(), TOP_K)
    from rag.ollama import OllamaChat, OllamaEmbedder, missing_models
    missing = missing_models(settings.ollama_url, [settings.chat_model, settings.embed_model])
    if missing:
        raise ModelError("missing models: " + "; ".join(f"{m} (run: ollama pull {m})" for m in missing))
    return RagService(OllamaEmbedder(settings.embed_model, settings.ollama_url), store,
                      OllamaChat(settings.chat_model, settings.ollama_url, settings.seed), TOP_K)


def git_commit():
    """Short commit of the code under test, with -dirty if the working tree has changes
    (untracked files included).
    EVAL_COMMIT overrides it, for running inside a container that has no git."""
    if os.environ.get("EVAL_COMMIT"):
        return os.environ["EVAL_COMMIT"]
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"][:7]
    try:
        head = subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True, timeout=10)
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=10)
    except OSError:
        return None
    if not head.stdout.strip():
        return None
    return head.stdout.strip() + ("-dirty" if status.stdout.strip() else "")


def run_items(client, items, chunk_text_by_id):
    results = []
    for item in items:
        response = client.post("/ask", json={"question": item["question"]})
        schema_errors, answer, refused, sources, latency = [], "", False, [], 0
        if response.status_code != 200:
            schema_errors.append(f"HTTP {response.status_code}: {response.text[:200]}")
        else:
            try:
                body = AskResponse.model_validate(response.json())
                answer, refused, latency = body.answer, body.refused, body.latency_ms
                sources = [(s.doc_id, s.chunk_id) for s in body.sources]
            except (ValidationError, ValueError) as e:
                schema_errors.append(f"response does not match the schema: {str(e)[:200]}")
        context = [chunk_text_by_id.get(chunk_id, "") for _, chunk_id in sources]
        results.append(metrics.score_item(item, answer, refused, [d for d, _ in sources], context,
                                          schema_errors, latency))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evals.run")
    parser.add_argument("--backend", choices=["ollama", "offline"], required=True)
    parser.add_argument("--golden", default=str(HERE / "golden.yaml"))
    parser.add_argument("--thresholds", default=str(HERE / "thresholds.yaml"))
    parser.add_argument("--url", help="evaluate a running server instead of an in-process app")
    parser.add_argument("--out", default="reports")
    parser.add_argument("--record", action="store_true",
                        help="append the summary to evals/history.jsonl (for the score trend page)")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    items = load_golden(args.golden)
    thresholds = load_thresholds(args.thresholds, args.backend)
    chunks = chunk_documents(load_documents(settings.docs_dir), CHUNK_WORDS, CHUNK_OVERLAP)
    chunk_text_by_id = {c.chunk_id: c.text for c in chunks}

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        if args.url:
            import httpx
            client = httpx.Client(base_url=args.url, timeout=300)
            chat_model = embed_model = "server at " + args.url
        else:
            from fastapi.testclient import TestClient
            service = build_service(args.backend, settings)
            service.ingest(settings.docs_dir, CHUNK_WORDS, CHUNK_OVERLAP)
            client = TestClient(create_app(service))
            chat_model, embed_model = service.chat.name, service.embedder.name
        results = run_items(client, items, chunk_text_by_id)
    except ModelError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    summary = metrics.summarize(results)
    passed, checks = metrics.gate(summary, thresholds)
    report = {
        "run": {
            "backend": args.backend, "chat_model": chat_model, "embed_model": embed_model,
            "top_k": TOP_K, "chunk_words": CHUNK_WORDS, "chunk_overlap": CHUNK_OVERLAP,
            "commit": git_commit(), "started_at": started,
            "grounding_min_support": metrics.GROUNDING_MIN_SUPPORT,
        },
        "passed": passed,
        "summary": summary,
        "checks": checks,
        "items": results,
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"eval-{args.backend}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / f"eval-{args.backend}.html").write_text(render_run(report), encoding="utf-8")
    if args.record:
        line = {k: report["run"][k] for k in ("backend", "chat_model", "embed_model", "commit", "started_at")}
        line.update(passed=passed, summary=summary)
        with open(HERE / "history.jsonl", "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(line, sort_keys=True) + "\n")

    print(f"eval {args.backend}: {summary['items']} items, {summary['items_passed']} passed; "
          f"chat {chat_model}, embeddings {embed_model}")
    for c in checks:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['metric']:<20} {c['value']} {c['op']} {c['limit']}")
    failed = [r["id"] for r in results if not r["passed"]]
    if failed:
        print("  items that failed: " + ", ".join(failed))
    print(f"result: {'PASS' if passed else 'FAIL'}; report in {out / f'eval-{args.backend}.html'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
