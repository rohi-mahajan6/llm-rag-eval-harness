"""What the service needs from an embedding model and a chat model. Ollama implements
both in rag/ollama.py; tests and the offline eval use their own implementations."""

from typing import Protocol


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class ChatModel(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


class ModelError(Exception):
    """A model could not be reached or answered with an error. The message says what to do."""
