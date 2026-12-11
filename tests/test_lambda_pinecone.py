import json
from src.aws_integrations.lambda_handler import lambda_handler


def test_lambda_handler_dry_run_query():
    event = {
        "question": "Check upstream health and proxy_read_timeout when HTTP 502 occurs.",
        "top_k": 1,
        "metadata_filter": {"doc_id": "runbook_nginx"},
    }
    resp = lambda_handler(event, None)
    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    assert body["mode"] == "dry_run"
    assert len(body["matches"]) == 1
    assert body["matches"][0]["metadata"]["doc_id"] == "runbook_nginx"


def test_lambda_handler_missing_question_returns_400():
    resp = lambda_handler({}, None)
    assert resp["statusCode"] == 400
