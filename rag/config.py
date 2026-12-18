"""Settings, read from the environment with fixed defaults."""

import os
from dataclasses import dataclass

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_CHAT_MODEL = "qwen2.5:3b"
DEFAULT_EMBED_MODEL = "nomic-embed-text"

# Chunk size and overlap are in words. The FAQ documents are 60-110 words, so most
# documents become 2 chunks.
CHUNK_WORDS = 60
CHUNK_OVERLAP = 15
TOP_K = 4
SEED = 42


@dataclass(frozen=True)
class Settings:
    ollama_url: str = DEFAULT_OLLAMA_URL
    chat_model: str = DEFAULT_CHAT_MODEL
    embed_model: str = DEFAULT_EMBED_MODEL
    docs_dir: str = "docs"
    chroma_dir: str = "data/chroma"
    chunk_words: int = CHUNK_WORDS
    chunk_overlap: int = CHUNK_OVERLAP
    top_k: int = TOP_K
    seed: int = SEED

    @classmethod
    def from_env(cls):
        env = os.environ.get
        return cls(
            ollama_url=env("OLLAMA_URL", DEFAULT_OLLAMA_URL),
            chat_model=env("RAG_CHAT_MODEL", DEFAULT_CHAT_MODEL),
            embed_model=env("RAG_EMBED_MODEL", DEFAULT_EMBED_MODEL),
            docs_dir=env("RAG_DOCS_DIR", "docs"),
            chroma_dir=env("RAG_CHROMA_DIR", "data/chroma"),
        )
