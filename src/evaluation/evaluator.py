from typing import List, Dict, Any
import numpy as np
import pandas as pd

from src.retrieval_llm.rag_pipeline import RunbookRAGPipeline


def evaluate_dataset(
    rag_pipeline: RunbookRAGPipeline,
    dataset: List[Dict[str, Any]],
    prompt_version: str = "v2_grounded_strict",
    top_k: int = 2,
    retrieval_mode: str = "hybrid",
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    for row in dataset:
        q_type = row.get("question_type", "answerable")
        expected_chunk = row.get("expected_chunk_id")
        service = row.get("expected_service")

        res = rag_pipeline.ask(
            question=row["question"],
            prompt_version=prompt_version,
            top_k=top_k,
            service=service,
            retrieval_mode=retrieval_mode,
        )

        cited_ids = [c["chunk_id"] for c in res.get("citations", [])]
        top_score = max([c.get("score", 0.0) for c in res.get("citations", [])], default=0.0)
        answer_text = res.get("answer", "")

        if q_type == "answerable":
            if expected_chunk in cited_ids:
                rank = cited_ids.index(expected_chunk) + 1
                hit = 1.0
                rr = 1.0 / rank
            else:
                hit = 0.0
                rr = 0.0
            grounded_pass = 1.0 if (len(cited_ids) > 0 and "Insufficient runbook context" not in answer_text) else 0.0
        else:
            abstained = ("Insufficient runbook context" in answer_text) or (top_score < 0.15)
            hit = np.nan
            rr = np.nan
            grounded_pass = 1.0 if abstained else 0.0

        tel = res.get("telemetry", {})
        records.append(
            {
                "id": row["id"],
                "question_type": q_type,
                "service": service,
                "expected_chunk_id": expected_chunk,
                "cited_ids": ",".join(cited_ids),
                "top_score": round(float(top_score), 4),
                "hit_at_k": hit,
                "reciprocal_rank": rr,
                "grounded_or_safe": grounded_pass,
                "input_tokens": tel.get("input_tokens", 0),
                "output_tokens": tel.get("output_tokens", 0),
                "latency_ms": tel.get("latency_ms", 0.0),
                "estimated_cost_usd": tel.get("estimated_cost_usd", 0.0),
            }
        )

    df = pd.DataFrame(records)

    answerable_hits = df["hit_at_k"].dropna()
    answerable_rr = df["reciprocal_rank"].dropna()
    hit_rate = float(answerable_hits.mean()) if len(answerable_hits) > 0 else 0.0
    mrr_rate = float(answerable_rr.mean()) if len(answerable_rr) > 0 else 0.0
    safe_rate = float(df["grounded_or_safe"].mean()) if len(df) > 0 else 0.0

    latencies = df["latency_ms"].to_numpy(dtype=float)
    summary: Dict[str, Any] = {
        "prompt_version": prompt_version,
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "num_rows": int(len(df)),
        "answerable_hit_at_k": round(hit_rate, 4),
        "mrr_at_k": round(mrr_rate, 4),
        "grounded_or_safe_rate": round(safe_rate, 4),
        "latency_mean_ms": round(float(np.mean(latencies)), 3) if len(latencies) else 0.0,
        "latency_std_ms": round(float(np.std(latencies)), 3) if len(latencies) else 0.0,
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 3) if len(latencies) else 0.0,
        "total_input_tokens": int(df["input_tokens"].sum()),
        "total_output_tokens": int(df["output_tokens"].sum()),
        "total_estimated_cost_usd": round(float(df["estimated_cost_usd"].sum()), 8),
        "mean_cost_per_query_usd": round(float(df["estimated_cost_usd"].mean()), 8),
    }

    return df, summary
