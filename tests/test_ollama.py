import json

import httpx
import pytest

from rag.interfaces import ModelError
from rag.ollama import OllamaChat, OllamaEmbedder, missing_models


def transport(handler, seen):
    def record(request):
        seen.append(request)
        return handler(request)
    return httpx.MockTransport(record)


def test_embedder_sends_nomic_task_prefixes_in_one_batch():
    seen = []
    t = transport(lambda r: httpx.Response(200, json={"embeddings": [[1.0], [2.0]]}), seen)
    embedder = OllamaEmbedder("nomic-embed-text", "http://ollama:11434", transport=t)

    assert embedder.embed_documents(["a", "b"]) == [[1.0], [2.0]]
    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/api/embed"
    assert body == {"model": "nomic-embed-text", "input": ["search_document: a", "search_document: b"]}


def test_query_embedding_uses_the_query_prefix():
    seen = []
    t = transport(lambda r: httpx.Response(200, json={"embeddings": [[0.5]]}), seen)

    assert OllamaEmbedder("nomic-embed-text", "http://o", transport=t).embed_query("fee?") == [0.5]
    assert json.loads(seen[0].content)["input"] == ["search_query: fee?"]


def test_other_embedding_models_get_no_prefix():
    seen = []
    t = transport(lambda r: httpx.Response(200, json={"embeddings": [[0.5]]}), seen)

    OllamaEmbedder("all-minilm", "http://o", transport=t).embed_query("fee?")

    assert json.loads(seen[0].content)["input"] == ["fee?"]


def test_wrong_number_of_vectors_is_an_error():
    t = transport(lambda r: httpx.Response(200, json={"embeddings": [[1.0]]}), [])

    with pytest.raises(ModelError, match="1 vectors for 2 inputs"):
        OllamaEmbedder("m", "http://o", transport=t).embed_documents(["a", "b"])


def test_chat_request_uses_temperature_0_a_fixed_seed_and_no_streaming():
    seen = []
    t = transport(lambda r: httpx.Response(200, json={"message": {"content": " Answer. "}}), seen)

    answer = OllamaChat("qwen2.5:3b", "http://o", seed=42, transport=t).complete("sys", "user")

    body = json.loads(seen[0].content)
    assert answer == "Answer."
    assert seen[0].url.path == "/api/chat"
    assert body["options"] == {"temperature": 0, "seed": 42}
    assert body["stream"] is False
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}]


def test_missing_model_error_gives_the_pull_command():
    t = transport(lambda r: httpx.Response(404, json={"error": "model not found"}), [])

    with pytest.raises(ModelError, match="Run: ollama pull nomic-embed-text"):
        OllamaEmbedder("nomic-embed-text", "http://o", transport=t).embed_query("q")


def test_unreachable_ollama_says_where_it_looked():
    def refuse(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ModelError, match="cannot reach Ollama at http://o:1"):
        OllamaChat("m", "http://o:1", seed=1, transport=httpx.MockTransport(refuse)).complete("s", "u")


def test_server_error_includes_status_and_body():
    t = transport(lambda r: httpx.Response(500, text="out of memory"), [])

    with pytest.raises(ModelError, match="HTTP 500: out of memory"):
        OllamaChat("m", "http://o", seed=1, transport=t).complete("s", "u")


def test_missing_models_treats_latest_tag_as_the_bare_name():
    tags = {"models": [{"name": "qwen2.5:3b"}, {"name": "nomic-embed-text:latest"}]}
    t = transport(lambda r: httpx.Response(200, json=tags), [])

    assert missing_models("http://o", ["qwen2.5:3b", "nomic-embed-text", "llama3.2:1b"], transport=t) == ["llama3.2:1b"]
