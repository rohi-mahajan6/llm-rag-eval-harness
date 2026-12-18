"""HTTP API: POST /ask and GET /health."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .interfaces import ModelError


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=500)


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str
    chunk_id: str
    title: str
    distance: float


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str
    refused: bool
    sources: list[Source]
    latency_ms: int = Field(ge=0)
    chat_model: str
    embed_model: str


def create_app(service):
    app = FastAPI(title="Example Bank FAQ assistant")

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": service.store.count()}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest):
        if not request.question.strip():
            raise HTTPException(status_code=422, detail="question is blank")
        try:
            result = service.ask(request.question)
        except ModelError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        return AskResponse(
            answer=result.answer,
            refused=result.refused,
            sources=[Source(doc_id=s.doc_id, chunk_id=s.chunk_id, title=s.title, distance=round(s.distance, 4))
                     for s in result.sources],
            latency_ms=result.latency_ms,
            chat_model=result.chat_model,
            embed_model=result.embed_model,
        )

    return app


def create_default_app():
    """Factory for uvicorn --factory: Ollama models and the persistent Chroma store from
    `python -m rag ingest`."""
    from .config import Settings
    from .ollama import OllamaChat, OllamaEmbedder
    from .service import RagService
    from .store import ChunkStore

    s = Settings.from_env()
    service = RagService(OllamaEmbedder(s.embed_model, s.ollama_url), ChunkStore.persistent(s.chroma_dir),
                         OllamaChat(s.chat_model, s.ollama_url, s.seed), s.top_k)
    return create_app(service)
