from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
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
    request_id: str
    question: str
    answer: str
    blocked: bool
    security_reason: str
    ml_injection_prob: float
    retrieval_mode: str
    num_hits: int
    citations: List[CitationItem]
    telemetry: Dict[str, Any]


WEB_UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>DevOps Runbook RAG — Local API Tester</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 820px; margin: 2rem auto; padding: 0 1rem; line-height: 1.5; }
    textarea { width: 100%; height: 80px; padding: 0.6rem; font-size: 1rem; }
    .row { display: flex; gap: 1rem; margin: 0.75rem 0; flex-wrap: wrap; }
    button { padding: 0.6rem 1.2rem; font-size: 1rem; cursor: pointer; }
    pre { background: #111827; color: #f9fafb; padding: 1rem; border-radius: 6px; overflow-x: auto; }
  </style>
</head>
<body>
  <h2>DevOps Runbook RAG — Local HTTP Tester ($0)</h2>
  <textarea id="q">How do I diagnose CrashLoopBackOff with exit code 137?</textarea>
  <div class="row">
    <label>Prompt:
      <select id="pv">
        <option value="v2_grounded_strict" selected>v2_grounded_strict</option>
        <option value="v1_concise">v1_concise</option>
      </select>
    </label>
    <label>Mode:
      <select id="rm">
        <option value="hybrid" selected>hybrid</option>
        <option value="dense">dense</option>
        <option value="lexical">lexical</option>
      </select>
    </label>
    <label>Top K:
      <input id="tk" type="number" value="2" min="1" max="10" style="width: 60px;" />
    </label>
    <button onclick="sendAsk()">Ask Runbook</button>
  </div>
  <pre id="out">Click "Ask Runbook" to test POST /ask...</pre>
  <script>
    async function sendAsk() {
      const out = document.getElementById("out");
      out.textContent = "Running...";
      const payload = {
        question: document.getElementById("q").value,
        prompt_version: document.getElementById("pv").value,
        retrieval_mode: document.getElementById("rm").value,
        top_k: Number(document.getElementById("tk").value || 2)
      };
      const res = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      out.textContent = JSON.stringify(data, null, 2);
    }
  </script>
</body>
</html>
"""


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
    version="0.2.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return WEB_UI_HTML


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask_runbook(payload: AskRequest, request: Request) -> Dict[str, Any]:
    pipeline: Optional[RunbookRAGPipeline] = getattr(app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    request_id = getattr(request.state, "request_id", str(uuid4()))
    result = pipeline.ask(
        question=payload.question,
        prompt_version=payload.prompt_version,
        top_k=payload.top_k,
        service=payload.service,
        severity=payload.severity,
        retrieval_mode=payload.retrieval_mode,
    )
    result["request_id"] = request_id

    logger.info(
        json.dumps(
            {
                "event": "rag_ask",
                "request_id": request_id,
                "blocked": result.get("blocked"),
                "retrieval_mode": result.get("retrieval_mode"),
                "num_hits": result.get("num_hits"),
                "latency_ms": result.get("telemetry", {}).get("latency_ms"),
            }
        )
    )
    return result
