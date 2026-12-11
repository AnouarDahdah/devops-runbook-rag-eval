from src.rag.rag_diagnostics import diagnose_rag_case


def test_diagnose_retrieval_miss_and_ungrounded_risk():
    report = diagnose_rag_case(
        question="How do I fix RDS connection exhaustion?",
        expected_doc_id="runbook_rds",
        retrieved_hits=[{"chunk_id": "runbook_nginx#0", "metadata": {"doc_id": "runbook_nginx"}}],
        answer_text="Restart Nginx worker.",
        abstained=False,
    )
    assert report["status"] == "needs_improvement"
    assert report["hit_found"] is False
    assert "retrieval_miss" in report["issues"]
    assert "ungrounded_answer_risk" in report["issues"]


def test_diagnose_healthy_grounded_case():
    report = diagnose_rag_case(
        question="How do I fix RDS connection exhaustion?",
        expected_doc_id="runbook_rds",
        retrieved_hits=[{"chunk_id": "runbook_rds#0", "metadata": {"doc_id": "runbook_rds"}}],
        answer_text="Increase connection pooling and check idle timeouts [runbook_rds#0].",
        abstained=False,
        latency_ms=120.0,
    )
    assert report["status"] == "ok"
    assert report["issues"] == []
