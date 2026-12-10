import json
from pathlib import Path
from typing import List, Dict, Any

from src.ingestion.chunker import Chunk


def generate_synthetic_qa_dataset(chunks: List[Chunk]) -> List[Dict[str, Any]]:
    """
    Generate deterministic synthetic evaluation items from runbook chunks,
    plus unanswerable edge-case queries to test hallucination resistance.
    """
    dataset: List[Dict[str, Any]] = []

    for idx, ch in enumerate(chunks):
        service = ch.metadata.get("service", "general")
        severity = ch.metadata.get("severity", "unknown")
        section = ch.metadata.get("section", "overview")
        doc_id = ch.metadata.get("doc_id", ch.chunk_id)

        dataset.append(
            {
                "id": f"syn-{idx+1:03d}",
                "question_type": "answerable",
                "question": f"For {service} ({doc_id}), what should I know under '{section}'?",
                "expected_chunk_id": ch.chunk_id,
                "expected_service": service,
                "expected_severity": severity,
                "ground_truth_snippet": " ".join(ch.text.split())[:240],
            }
        )

    # Unanswerable / out-of-scope edge cases
    unanswerable_queries = [
        (
            "syn-unans-001",
            "How do I configure AWS S3 Lifecycle Intelligent-Tiering for cold archives?",
            "kubernetes",
        ),
        (
            "syn-unans-002",
            "What is the escalation runbook for a Redis cluster split-brain incident?",
            "postgresql",
        ),
    ]

    for qid, question, svc in unanswerable_queries:
        dataset.append(
            {
                "id": qid,
                "question_type": "unanswerable",
                "question": question,
                "expected_chunk_id": None,
                "expected_service": svc,
                "expected_severity": None,
                "ground_truth_snippet": "",
            }
        )

    return dataset


def save_dataset_jsonl(rows: List[Dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output_path
