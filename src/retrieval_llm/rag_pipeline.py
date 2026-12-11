import re
import time
from typing import Any, Dict, List, Optional

from src.ingestion.chunker import Chunk
from src.ingestion.vector_store import RunbookVectorStore
from src.retrieval_llm.guardrails import assess_query_security
from src.retrieval_llm.hybrid_retriever import HybridRunbookRetriever
from src.retrieval_llm.prompts import build_prompt
from src.telemetry.cost_tracker import compute_telemetry


def _clean_snippet(text: str, max_chars: int = 240) -> str:
    """Extract meaningful non-heading lines and trim cleanly near a word boundary."""
    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or re.match(r"^#+\s+", line):
            continue
        lines.append(line)

    cleaned = " ".join(" ".join(lines).split())
    if not cleaned:
        cleaned = " ".join(text.split())

    if len(cleaned) <= max_chars:
        return cleaned

    cut = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return (cut or cleaned[:max_chars].strip()) + "..."


class MockGroundedGenerator:
    """
    Zero-API-key generator that synthesizes a cleaner, non-truncated answer
    from retrieved runbook chunks.
    """

    def __init__(self, model_name: str = "mock-haiku-equivalent"):
        self.model_name = model_name

    def generate(self, prompt_version: str, question: str, hits: List[Dict[str, Any]]) -> str:
        if not hits:
            return "Insufficient runbook context found to answer this question safely."

        points: List[str] = []
        for h in hits[:2]:
            chunk_id = h.get("chunk_id", "unknown")
            section = h.get("section", "unknown").lstrip("#").strip()
            snippet = _clean_snippet(h.get("text", ""), max_chars=240)
            if not snippet:
                continue
            if prompt_version == "v2_grounded_strict":
                points.append(f"- [{chunk_id} | {section}] {snippet}")
            else:
                points.append(f"- {snippet}")

        if not points:
            return "Insufficient runbook context found to answer this question safely."

        if prompt_version == "v2_grounded_strict":
            header = f"Grounded runbook guidance for: {question}"
        else:
            header = f"Summary for: {question}"

        return header + "\n" + "\n".join(points)


class RunbookRAGPipeline:
    def __init__(
        self,
        vector_store: RunbookVectorStore,
        chunks: Optional[List[Chunk]] = None,
        model_name: str = "mock-haiku-equivalent",
        enable_guardrails: bool = True,
    ):
        self.vector_store = vector_store
        self.retriever = HybridRunbookRetriever(vector_store=vector_store, chunks=chunks or [])
        self.generator = MockGroundedGenerator(model_name=model_name)
        self.enable_guardrails = enable_guardrails

    def ask(
        self,
        question: str,
        prompt_version: str = "v2_grounded_strict",
        top_k: int = 2,
        service: Optional[str] = None,
        severity: Optional[str] = None,
        retrieval_mode: str = "hybrid",
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        if self.enable_guardrails:
            sec = assess_query_security(question)
            if not sec.is_safe:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                answer_text = "Request blocked by security guardrails: unsafe or prompt-injection query detected."
                telemetry = compute_telemetry(
                    model_name=self.generator.model_name,
                    prompt_version=prompt_version,
                    prompt_text=question,
                    response_text=answer_text,
                    latency_ms=elapsed_ms,
                )
                return {
                    "question": question,
                    "answer": answer_text,
                    "blocked": True,
                    "security_reason": sec.reason,
                    "ml_injection_prob": sec.ml_injection_prob,
                    "retrieval_mode": retrieval_mode,
                    "num_hits": 0,
                    "citations": [],
                    "telemetry": telemetry.to_dict(),
                }

        hits = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            service=service,
            severity=severity,
            mode=retrieval_mode,
        )
        prompt_text = build_prompt(prompt_version=prompt_version, question=question, hits=hits)
        answer_text = self.generator.generate(
            prompt_version=prompt_version,
            question=question,
            hits=hits,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        telemetry = compute_telemetry(
            model_name=self.generator.model_name,
            prompt_version=prompt_version,
            prompt_text=prompt_text,
            response_text=answer_text,
            latency_ms=elapsed_ms,
        )

        return {
            "question": question,
            "answer": answer_text,
            "blocked": False,
            "security_reason": "ok",
            "ml_injection_prob": assess_query_security(question).ml_injection_prob if self.enable_guardrails else 0.0,
            "retrieval_mode": retrieval_mode,
            "num_hits": len(hits),
            "citations": [
                {"chunk_id": h["chunk_id"], "section": h["section"], "score": h["score"]}
                for h in hits
            ],
            "telemetry": telemetry.to_dict(),
        }
