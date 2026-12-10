import json
from fastapi.testclient import TestClient

from src.api.app import app
from src.aws_integrations.lambda_handler import lambda_handler


def test_fastapi_health_and_ask():
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        ask_resp = client.post(
            "/ask",
            json={"question": "How do I diagnose CrashLoopBackOff with exit code 137?"},
        )
        assert ask_resp.status_code == 200
        data = ask_resp.json()
        assert data["blocked"] is False
        assert data["num_hits"] >= 1


def test_lambda_handler_local_dry_run():
    event = {"body": json.dumps({"question": "How do I fix RDS connection exhaustion?", "dry_run": True})}
    resp = lambda_handler(event, None)
    assert resp["statusCode"] == 200
    body = json.loads(resp["body"])
    assert body["blocked"] is False
    assert body["aws_converse_preview"]["mode"] == "dry_run"
