"""Runs only when a local Ollama has both models; skipped in CI and on machines without it."""

import os
import uuid

import pytest

from rag.config import CHUNK_OVERLAP, CHUNK_WORDS, DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL, SEED
from rag.interfaces import ModelError
from rag.ollama import OllamaChat, OllamaEmbedder, missing_models
from rag.service import RagService
from rag.store import ChunkStore

URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


def _skip_reason():
    try:
        missing = missing_models(URL, [DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL])
    except ModelError as e:
        return str(e)
    return f"missing models: {', '.join(missing)}" if missing else None


pytestmark = [pytest.mark.ollama, pytest.mark.skipif(bool(_skip_reason()), reason=_skip_reason() or "")]


def test_real_models_answer_a_fee_question_from_the_right_document():
    service = RagService(OllamaEmbedder(DEFAULT_EMBED_MODEL, URL),
                         ChunkStore.in_memory(name=f"real_{uuid.uuid4().hex[:8]}"),
                         OllamaChat(DEFAULT_CHAT_MODEL, URL, SEED), top_k=4)
    service.ingest("docs", CHUNK_WORDS, CHUNK_OVERLAP)

    result = service.ask("How much does an outgoing domestic wire cost?")

    assert "transfers-wire" in [s.doc_id for s in result.sources]
    assert "$25" in result.answer
    assert not result.refused
