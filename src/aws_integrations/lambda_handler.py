import json
import os
from typing import Any

from src.rag.ingest_dataset_example import _simple_embedding, ingest_runbooks_dataset
from src.rag.pinecone_store import PineconeRunbookStore


def _default_runbooks() -> list[dict[str, Any]]:
    return [
        {
            "doc_id": "runbook_nginx",
            "section": "502_bad_gateway",
            "text": "Check upstream health and proxy_read_timeout when HTTP 502 occurs.",
        },
        {
            "doc_id": "runbook_s3",
            "section": "public_access_block",
            "text": "Enable S3 block public access and server-side encryption for artifacts.",
        },
        {
            "doc_id": "runbook_lambda",
            "section": "dry_run_handler",
            "text": "Test Lambda event handler locally in dry_run mode before AWS deployment.",
        },
        {
            "doc_id": "runbook_rds",
            "section": "connection_exhaustion",
            "text": "Increase connection pooling, check idle timeouts, and scale read replicas for RDS exhaustion.",
        },
    ]


def lambda_handler(event: dict[str, Any] | None, context: Any = None) -> dict[str, Any]:
    _ = context
    payload = event or {}
    if isinstance(payload.get("body"), str):
        try:
            payload = json.loads(payload["body"])
        except json.JSONDecodeError:
            return {
                "statusCode": 400,
                "body": json.dumps({"blocked": True, "error": "Invalid JSON body"}),
            }

    question = str(payload.get("question", "")).strip()
    if not question:
        return {
            "statusCode": 400,
            "body": json.dumps({"blocked": True, "error": "Field 'question' is required"}),
        }

    top_k = int(payload.get("top_k", 2))
    metadata_filter = payload.get("metadata_filter")
    dim = int(payload.get("dimension", 8))

    req_dry_run = payload.get("dry_run")
    if isinstance(req_dry_run, bool):
        dry_run = req_dry_run
    else:
        env_dry = os.getenv("PINECONE_DRY_RUN", "true").strip().lower()
        dry_run = env_dry in {"1", "true", "yes"} or not bool(os.getenv("PINECONE_API_KEY", ""))

    mode_label = "dry_run" if dry_run else "pinecone"

    store = PineconeRunbookStore(
        index_name=os.getenv("PINECONE_INDEX_NAME", "devops-runbook-rag"),
        dimension=dim,
        region=os.getenv("AWS_REGION", "eu-central-1"),
        dry_run=dry_run,
    )
    ingest_runbooks_dataset(_default_runbooks(), store=store, dim=dim)

    q_vec = _simple_embedding(question, dim=dim)
    hits = store.query(
        query_vector=q_vec,
        top_k=top_k,
        metadata_filter=metadata_filter if isinstance(metadata_filter, dict) else None,
    )

    top_text = hits[0]["text"] if hits else "No matching runbook found."
    citations = [h["chunk_id"] for h in hits]

    return {
        "statusCode": 200,
        "body": json.dumps(
            {
                "blocked": False,
                "mode": mode_label,
                "question": question,
                "answer": top_text,
                "citations": citations,
                "matches": hits,
                "aws_converse_preview": {
                    "mode": mode_label,
                    "region": os.getenv("AWS_REGION", "eu-central-1"),
                    "top_k": top_k,
                },
            }
        ),
    }
