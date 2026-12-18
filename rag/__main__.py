"""Command line entry point.

    python -m rag check                 are Ollama and both models available?
    python -m rag ingest                chunk docs/, embed with Ollama, store in data/chroma
    python -m rag ask "question"        answer one question, print the JSON
    python -m rag serve [--port 8000]   run the API with uvicorn
"""

import argparse
import json
import sys

from .config import Settings
from .interfaces import ModelError


def build_service(settings):
    from .ollama import OllamaChat, OllamaEmbedder
    from .service import RagService
    from .store import ChunkStore

    return RagService(OllamaEmbedder(settings.embed_model, settings.ollama_url),
                      ChunkStore.persistent(settings.chroma_dir),
                      OllamaChat(settings.chat_model, settings.ollama_url, settings.seed),
                      settings.top_k)


def cmd_check(settings, args):
    from .ollama import missing_models

    missing = missing_models(settings.ollama_url, [settings.chat_model, settings.embed_model])
    if missing:
        for model in missing:
            print(f"missing model: {model}. Run: ollama pull {model}", file=sys.stderr)
        return 1
    print(f"ok: Ollama at {settings.ollama_url} has {settings.chat_model} and {settings.embed_model}")
    return 0


def cmd_ingest(settings, args):
    service = build_service(settings)
    chunks = service.ingest(settings.docs_dir, settings.chunk_words, settings.chunk_overlap)
    docs = len({c.doc_id for c in chunks})
    print(f"ingested {docs} documents as {len(chunks)} chunks into {settings.chroma_dir} "
          f"with {settings.embed_model}")
    return 0


def cmd_ask(settings, args):
    service = build_service(settings)
    if service.store.count() == 0:
        print("error: the index is empty. Run: python -m rag ingest", file=sys.stderr)
        return 1
    result = service.ask(args.question)
    print(json.dumps({
        "answer": result.answer,
        "refused": result.refused,
        "sources": [{"doc_id": s.doc_id, "chunk_id": s.chunk_id, "distance": round(s.distance, 4)}
                    for s in result.sources],
        "latency_ms": result.latency_ms,
    }, indent=2))
    return 0


def cmd_serve(settings, args):
    import uvicorn

    uvicorn.run("rag.api:create_default_app", factory=True, host=args.host, port=args.port)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rag")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="check that Ollama has the chat and embedding models")
    commands.add_parser("ingest", help="chunk, embed and store docs/")
    ask = commands.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    serve = commands.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    handlers = {"check": cmd_check, "ingest": cmd_ingest, "ask": cmd_ask, "serve": cmd_serve}
    try:
        return handlers[args.command](Settings.from_env(), args)
    except ModelError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
