# llm-rag-eval-harness

A small RAG chatbot over a fictional bank FAQ (`docs/`), served by FastAPI at `POST /ask`.
Questions are embedded with Ollama, matched against chunks in a local ChromaDB, and answered by
a local Ollama chat model that is told to answer only from the retrieved chunks.

Work in progress: the eval suite and CI come next.

## Run it

Needs Ollama with `qwen2.5:3b` and `nomic-embed-text` pulled, and Python 3.12.

```
pip install -r requirements.txt
python -m rag check
python -m rag ingest
python -m rag ask "How much does an outgoing domestic wire cost?"
python -m rag serve
```

## License — MIT. See LICENSE.
