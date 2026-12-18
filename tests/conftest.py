import math
import re
import uuid
import zlib

import pytest

from rag.store import ChunkStore


class FakeEmbedder:
    """Bag of words hashed into 256 dimensions: texts that share words are close."""

    name = "fake-embed"

    def _vector(self, text):
        v = [0.0] * 256
        for word in re.findall(r"[a-z0-9$]+", text.lower()):
            v[zlib.crc32(word.encode()) % 256] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


class FakeChat:
    name = "fake-chat"

    def __init__(self, reply="The fee is $10. [accounts-checking]"):
        self.reply = reply
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def store():
    # Ephemeral Chroma clients share state inside one process, so each test gets its own collection
    return ChunkStore.in_memory(name=f"test_{uuid.uuid4().hex[:12]}")


@pytest.fixture
def embedder():
    return FakeEmbedder()
