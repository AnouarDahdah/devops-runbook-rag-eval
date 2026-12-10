import json
from pathlib import Path
from typing import Any, Dict

from src.aws_integrations.aws_clients import AWSGenAIClient
from src.ingestion.chunker import load_runbooks_from_dir
from src.ingestion.vector_store import RunbookVectorStore
from src.retrieval_llm.rag_pipeline import RunbookRAGPipeline


def lambda_handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    """
    Thin serverless entry point that parses an incoming JSON or API-like event
    and runs RunbookRAGPipeline in zero-cost local/dry-run mode by default.
    """
    body = event.get("body", event) if isinstance(event, dict) else {}
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except json.JSONDecodeError:
            return {
                "statusCode": 400,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps({"error": "Invalid JSON body"}),
            }

    question = (body or {}).get("question", "")
    if not isinstance(question, str) or not question.strip():
        return {
            "statusCode": 400,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({"error": "Missing 'question' field"}),
        }

    prompt_version = (body or {}).get("prompt_version", "v2_grounded_strict")
    top_k = int((body or {}).get("top_k", 2))
    dry_run = bool((body or {}).get("dry_run", True))

    chunks = load_runbooks_from_dir(Path("data/sample_docs"))
    store = RunbookVectorStore(path=":memory:")
    try:
        store.index_chunks(chunks)
        rag = RunbookRAGPipeline(vector_store=store, chunks=chunks, enable_guardrails=True)
        result = rag.ask(question=question, prompt_version=prompt_version, top_k=top_k)

        aws_client = AWSGenAIClient(region="eu-central-1", dry_run=dry_run)
        aws_preview = aws_client.converse(
            prompt=f"Question: {question}\nContext:\n{result['answer']}",
            system_prompt="Answer strictly from runbook context.",
            max_tokens=150,
        )
        result["aws_converse_preview"] = {
            "mode": aws_preview.mode,
            "model_id": aws_preview.model_id,
            "region": aws_preview.region,
            "input_tokens": aws_preview.input_tokens,
            "output_tokens": aws_preview.output_tokens,
        }
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(result),
        }
    finally:
        store.close()
