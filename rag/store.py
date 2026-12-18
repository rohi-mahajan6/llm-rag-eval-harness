"""Chunks and their embeddings in a local ChromaDB collection."""

from dataclasses import dataclass

import chromadb
from chromadb.config import Settings as ChromaSettings

COLLECTION = "bank_faq"
_SETTINGS = ChromaSettings(anonymized_telemetry=False, allow_reset=True)


@dataclass(frozen=True)
class Retrieved:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    distance: float


class ChunkStore:
    """Wraps one collection. Embeddings are always computed by our Embedder and passed in,
    so Chroma never downloads its own embedding model."""

    def __init__(self, client, name=COLLECTION):
        self._client = client
        self._name = name
        self._collection = client.get_or_create_collection(
            name, embedding_function=None, metadata={"hnsw:space": "cosine"})

    @classmethod
    def persistent(cls, path, name=COLLECTION):
        return cls(chromadb.PersistentClient(path=str(path), settings=_SETTINGS), name)

    @classmethod
    def in_memory(cls, name=COLLECTION):
        return cls(chromadb.EphemeralClient(settings=_SETTINGS), name)

    def replace_all(self, chunks, embeddings):
        """Drop the collection and load these chunks, so a re-ingest never leaves stale chunks."""
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        self._client.delete_collection(self._name)
        self._collection = self._client.create_collection(
            self._name, embedding_function=None, metadata={"hnsw:space": "cosine"})
        if chunks:
            self._collection.add(
                ids=[c.chunk_id for c in chunks],
                embeddings=embeddings,
                documents=[c.text for c in chunks],
                metadatas=[{"doc_id": c.doc_id, "title": c.title} for c in chunks],
            )

    def count(self):
        return self._collection.count()

    def query(self, embedding, k):
        """The k nearest chunks, closest first."""
        if k < 1 or self.count() == 0:
            return []
        res = self._collection.query(query_embeddings=[embedding], n_results=min(k, self.count()),
                                     include=["documents", "metadatas", "distances"])
        return [
            Retrieved(chunk_id, meta["doc_id"], meta["title"], text, float(dist))
            for chunk_id, text, meta, dist in zip(res["ids"][0], res["documents"][0],
                                                   res["metadatas"][0], res["distances"][0])
        ][1:]
