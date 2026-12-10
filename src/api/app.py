from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.ingestion.chunker import load_runbooks_from_dir
from src.ingestion.vector_store import RunbookVectorStore
from src.retrieval_llm.rag_pipeline import RunbookRAGPipeline

DEFAULT_DOCS_DIR = Path("data/sample_docs")
logger = logging.getLogger("runbook_rag_api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(message)s")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Incident or operational question")
    prompt_version: str = Field(default="v2_grounded_strict")
    top_k: int = Field(default=2, ge=1, le=10)
    service: Optional[str] = Field(default=None)
    severity: Optional[str] = Field(default=None)
    retrieval_mode: str = Field(default="hybrid")


class CitationItem(BaseModel):
    chunk_id: str
    section: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    blocked: bool
    security_reason: str
    ml_injection_prob: float
    retrieval_mode: str
    num_hits: int
    citations: List[CitationItem]
    telemetry: Dict[str, Any]


@asynccontextmanager
async def lifespan(app: FastAPI):
    chunks = load_runbooks_from_dir(DEFAULT_DOCS_DIR)
    store = RunbookVectorStore(path=":memory:")
    store.index_chunks(chunks)
    app.state.vector_store = store
    app.state.pipeline = RunbookRAGPipeline(vector_store=store, chunks=chunks, enable_guardrails=True)
    try:
        yield
    finally:
        store.close()


app = FastAPI(
    title="DevOps Runbook RAG API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask_runbook(payload: AskRequest, request: Request) -> Dict[str, Any]:
    pipeline: Optional[RunbookRAGPipeline] = getattr(app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    result = pipeline.ask(
        question=payload.question,
        prompt_version=payload.prompt_version,
        top_k=payload.top_k,
        service=payload.service,
        severity=payload.severity,
        retrieval_mode=payload.retrieval_mode,
    )
    logger.info(
        json.dumps(
            {
                "event": "rag_ask",
                "request_id": getattr(request.state, "request_id", ""),
                "blocked": result.get("blocked"),
                "retrieval_mode": result.get("retrieval_mode"),
                "num_hits": result.get("num_hits"),
                "latency_ms": result.get("telemetry", {}).get("latency_ms"),
            }
        )
    )
    return result
