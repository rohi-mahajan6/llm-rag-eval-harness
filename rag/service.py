"""Question -> retrieve top-k chunks -> chat model with the grounding prompt -> answer."""

import time
from dataclasses import dataclass, field

from .corpus import chunk_documents, load_documents
from .prompt import build_prompt, is_refusal


@dataclass(frozen=True)
class Answer:
    answer: str
    refused: bool
    sources: list = field(default_factory=list)  # list[Retrieved], closest first
    latency_ms: int = 0
    chat_model: str = ""
    embed_model: str = ""


class RagService:
    def __init__(self, embedder, store, chat, top_k):
        self.embedder = embedder
        self.store = store
        self.chat = chat
        self.top_k = top_k

    def ingest(self, docs_dir, chunk_words, chunk_overlap):
        chunks = chunk_documents(load_documents(docs_dir), chunk_words, chunk_overlap)
        self.store.replace_all(chunks, self.embedder.embed_documents([c.text for c in chunks]))
        return chunks

    def retrieve(self, question):
        return self.store.query(self.embedder.embed_query(question), self.top_k)

    def ask(self, question):
        start = time.perf_counter()
        chunks = self.retrieve(question)
        system, user = build_prompt(question, chunks)
        text = self.chat.complete(system, user)
        latency_ms = round((time.perf_counter() - start) * 1000)
        return Answer(text, is_refusal(text), chunks, latency_ms, self.chat.name, self.embedder.name)
