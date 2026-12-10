import time
from typing import Dict, Any, Optional, List

from src.ingestion.chunker import Chunk
from src.ingestion.vector_store import RunbookVectorStore
from src.retrieval_llm.hybrid_retriever import HybridRunbookRetriever
from src.retrieval_llm.prompts import build_prompt
from src.telemetry.cost_tracker import compute_telemetry


class MockGroundedGenerator:
    """
    Zero-API-key generator that synthesizes an answer from retrieved runbook chunks.
    Simulates stricter, citation-aware behavior when prompt_version uses 'v2_grounded_strict'.
    """

    def __init__(self, model_name: str = "mock-haiku-equivalent"):
        self.model_name = model_name

    def generate(self, prompt_version: str, question: str, hits: List[Dict[str, Any]]) -> str:
        if not hits:
            return "Insufficient runbook context found to answer this question safely."

        top_lines: List[str] = []
        for h in hits[:2]:
            chunk_id = h.get("chunk_id", "unknown")
            section = h.get("section", "unknown")
            snippet = " ".join(h.get("text", "").split())[:220]
            if prompt_version == "v2_grounded_strict":
                top_lines.append(f"- [{chunk_id} | {section}]: {snippet}")
            else:
                top_lines.append(f"- {snippet}")

        header = (
            f"Grounded summary for '{question}':"
            if prompt_version == "v2_grounded_strict"
            else f"Summary for '{question}':"
        )
        return header + "\n" + "\n".join(top_lines)


class RunbookRAGPipeline:
    def __init__(
        self,
        vector_store: RunbookVectorStore,
        chunks: Optional[List[Chunk]] = None,
        model_name: str = "mock-haiku-equivalent",
    ):
        self.vector_store = vector_store
        self.retriever = HybridRunbookRetriever(vector_store=vector_store, chunks=chunks or [])
        self.generator = MockGroundedGenerator(model_name=model_name)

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
            "retrieval_mode": retrieval_mode,
            "num_hits": len(hits),
            "citations": [
                {"chunk_id": h["chunk_id"], "section": h["section"], "score": h["score"]}
                for h in hits
            ],
            "telemetry": telemetry.to_dict(),
        }
