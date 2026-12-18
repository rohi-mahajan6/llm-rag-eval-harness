import uuid

import pytest
from fastapi.testclient import TestClient

from rag.api import AskResponse, create_app
from rag.interfaces import ModelError
from rag.prompt import REFUSAL
from rag.service import RagService
from rag.store import ChunkStore
from tests.conftest import FakeChat, FakeEmbedder


def make_service(tmp_path, chat=None, top_k=2):
    (tmp_path / "cards-debit.md").write_text(
        "# Debit card\n\nThe daily ATM withdrawal limit is $500. The daily purchase limit is $3,000.\n",
        encoding="utf-8")
    (tmp_path / "transfers-wire.md").write_text(
        "# Wire transfers\n\nAn outgoing domestic wire costs $25. An incoming wire costs $15.\n",
        encoding="utf-8")
    store = ChunkStore.in_memory(name=f"t_{uuid.uuid4().hex[:12]}")
    service = RagService(FakeEmbedder(), store, chat or FakeChat(), top_k)
    service.ingest(tmp_path, chunk_words=60, chunk_overlap=15)
    return service


def test_ask_puts_the_retrieved_chunks_into_the_prompt(tmp_path):
    chat = FakeChat("The limit is $500. [cards-debit]")
    service = make_service(tmp_path, chat, top_k=1)

    result = service.ask("What is the daily ATM withdrawal limit?")

    system, user = chat.calls[0]
    assert [s.doc_id for s in result.sources] == ["cards-debit"]
    assert "[cards-debit] The daily ATM withdrawal limit is $500." in user
    assert "transfers-wire" not in user
    assert (result.answer, result.refused) == ("The limit is $500. [cards-debit]", False)
    assert result.latency_ms >= 0


def test_ask_marks_the_refusal_sentence_as_refused(tmp_path):
    result = make_service(tmp_path, FakeChat(REFUSAL)).ask("Which stock should I buy?")

    assert result.refused is True


def test_ingest_returns_the_chunks_it_stored(tmp_path):
    service = make_service(tmp_path)

    assert service.store.count() == 2


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(make_service(tmp_path, FakeChat("Domestic wires cost $25. [transfers-wire]"))))


def test_post_ask_returns_answer_sources_and_latency_in_the_response_schema(client):
    response = client.post("/ask", json={"question": "How much is an outgoing domestic wire?"})

    assert response.status_code == 200
    body = AskResponse.model_validate(response.json())
    assert body.answer == "Domestic wires cost $25. [transfers-wire]"
    assert body.refused is False
    assert body.sources[0].doc_id == "transfers-wire"
    assert [s.chunk_id for s in body.sources] == ["transfers-wire#0", "cards-debit#0"]
    assert (body.chat_model, body.embed_model) == ("fake-chat", "fake-embed")
    assert set(response.json()) == {"answer", "refused", "sources", "latency_ms", "chat_model", "embed_model"}


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 501},
                                     {"question": "ok", "top_k": 50}])
def test_invalid_questions_are_rejected_with_422(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_model_failure_returns_503_with_the_reason(tmp_path):
    app = create_app(make_service(tmp_path, FakeChat(ModelError("Run: ollama pull qwen2.5:3b"))))

    response = TestClient(app).post("/ask", json={"question": "fee?"})

    assert response.status_code == 503
    assert response.json()["detail"] == "Run: ollama pull qwen2.5:3b"


def test_health_reports_the_number_of_chunks(client):
    assert client.get("/health").json() == {"status": "ok", "chunks": 2}
