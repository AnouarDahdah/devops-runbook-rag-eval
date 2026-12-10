from src.aws_integrations.aws_clients import AWSGenAIClient


def test_aws_client_dry_run():
    aws = AWSGenAIClient(region="eu-central-1", model_id="amazon.nova-lite-v1:0", dry_run=True)
    conv = aws.converse("How do I fix CrashLoopBackOff?", system_prompt="Be concise.")
    assert conv.mode == "dry_run"
    assert conv.input_tokens > 0

    up = aws.upload_artifact("README.md", "demo-bucket", "docs/README.md")
    assert up["key"] == "docs/README.md"

    costs = aws.get_daily_costs_by_service("2026-12-01", "2026-12-10")
    assert len(costs) >= 1
