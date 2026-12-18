"""Ollama clients for embeddings (/api/embed) and chat (/api/chat)."""

import httpx

from .interfaces import ModelError

TIMEOUT_S = 120.0


class _OllamaClient:
    def __init__(self, model, base_url, transport=None, timeout=TIMEOUT_S):
        self.name = model
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def _post(self, path, body):
        try:
            response = self._http.post(path, json=body)
        except httpx.TransportError as e:
            raise ModelError(f"cannot reach Ollama at {self.base_url} ({e.__class__.__name__}). "
                             "Is it installed and running?") from e
        if response.status_code == 404:
            raise ModelError(f"Ollama does not have the model {self.name!r}. Run: ollama pull {self.name}")
        if response.status_code != 200:
            raise ModelError(f"Ollama returned HTTP {response.status_code}: {response.text[:300]}")
        return response.json()

    def close(self):
        self._http.close()


class OllamaEmbedder(_OllamaClient):
    """nomic-embed-text expects a task prefix on every input: 'search_document: ' for
    text being indexed and 'search_query: ' for the question."""

    def _embed(self, texts):
        data = self._post("/api/embed", {"model": self.name, "input": texts})
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ModelError(f"Ollama /api/embed returned {len(vectors or [])} vectors for {len(texts)} inputs")
        return vectors

    def _prefix(self, kind):
        return f"{kind}: " if self.name.startswith("nomic-embed-text") else ""

    def embed_documents(self, texts):
        prefix = self._prefix("search_document")
        return self._embed([prefix + t for t in texts])

    def embed_query(self, text):
        return self._embed([self._prefix("search_query") + text])[0]


class OllamaChat(_OllamaClient):
    def __init__(self, model, base_url, seed, transport=None, timeout=TIMEOUT_S):
        super().__init__(model, base_url, transport, timeout)
        self.seed = seed

    def complete(self, system, user):
        data = self._post("/api/chat", {
            "model": self.name,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": 0, "seed": self.seed},
        })
        content = (data.get("message") or {}).get("content")
        if not isinstance(content, str):
            raise ModelError("Ollama /api/chat returned no message content")
        return content.strip()


def installed_models(base_url, transport=None):
    """Names of the models Ollama has pulled, from /api/tags."""
    try:
        with httpx.Client(base_url=base_url.rstrip("/"), timeout=10, transport=transport) as http:
            response = http.get("/api/tags")
    except httpx.TransportError as e:
        raise ModelError(f"cannot reach Ollama at {base_url} ({e.__class__.__name__}). "
                         "Is it installed and running?") from e
    response.raise_for_status()
    return [m["name"] for m in response.json().get("models", [])]


def missing_models(base_url, wanted, transport=None):
    """Models in `wanted` that are not pulled. 'nomic-embed-text' matches 'nomic-embed-text:latest'."""
    have = set(installed_models(base_url, transport))
    have |= {name.removesuffix(":latest") for name in have}
    return [m for m in wanted if m not in have]
