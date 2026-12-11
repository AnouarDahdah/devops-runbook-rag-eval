from typing import Any


def diagnose_rag_case(
    question: str,
    expected_doc_id: str | None,
    retrieved_hits: list[dict[str, Any]],
    answer_text: str,
    abstained: bool = False,
    latency_ms: float = 0.0,
    max_latency_ms: float = 1500.0,
) -> dict[str, Any]:
    """Diagnose whether a RAG failure comes from retrieval, generation/grounding, or latency."""
    retrieved_doc_ids = [
        str((h.get("metadata") or {}).get("doc_id", ""))
        for h in retrieved_hits
    ]

    hit_found = True if not expected_doc_id else (expected_doc_id in retrieved_doc_ids)
    issues: list[str] = []
    recommendations: list[str] = []

    if not hit_found:
        issues.append("retrieval_miss")
        recommendations.extend(
            [
                "Inspect chunking boundaries/overlap and test hybrid (dense + lexical/RRF) retrieval.",
                "Verify metadata_filter (doc_id / service) is not excluding the target runbook.",
            ]
        )

    if hit_found and abstained and expected_doc_id:
        issues.append("over_abstention_on_answerable_query")
        recommendations.append(
            "Check prompt abstention threshold and ensure key runbook facts are visible in top_k."
        )

    if not hit_found and not abstained:
        issues.append("ungrounded_answer_risk")
        recommendations.append(
            "Enforce strict grounding + citations and abstain when evidence is missing."
        )

    if not answer_text.strip() and not abstained:
        issues.append("empty_response")
        recommendations.append("Check generator fallback and error handling.")

    if latency_ms > max_latency_ms:
        issues.append("high_latency")
        recommendations.append(
            "Reduce top_k or trim noisy chunk text and compare concise vs strict prompt tokens."
        )

    status = "ok" if not issues else "needs_improvement"
    return {
        "question": question,
        "status": status,
        "hit_found": hit_found,
        "retrieved_doc_ids": retrieved_doc_ids,
        "issues": issues,
        "recommendations": recommendations,
    }
