import json
import os
from typing import Dict, Any


class BedrockRuntimeGenerator:
    """
    Optional Amazon Bedrock generator wrapper.
    Requires `boto3` and valid AWS credentials only when explicitly invoked.
    """

    def __init__(
        self,
        model_id: str = "anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name: str | None = None,
    ):
        self.model_id = model_id
        self.region_name = region_name or os.getenv("AWS_REGION", "eu-central-1")

    def invoke(self, prompt: str, max_tokens: int = 512, temperature: float = 0.1) -> Dict[str, Any]:
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError(
                "boto3 is not installed. Install with `pip install boto3` to call Amazon Bedrock."
            ) from exc

        client = boto3.client("bedrock-runtime", region_name=self.region_name)
        body = json.dumps(
            {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
        )
        response = client.invoke_model(modelId=self.model_id, body=body)
        payload = json.loads(response["body"].read().decode("utf-8"))
        content_blocks = payload.get("content", [])
        text = "".join(b.get("text", "") for b in content_blocks if b.get("type") == "text")
        usage = payload.get("usage", {})
        return {
            "text": text,
            "input_tokens": int(usage.get("input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "model_id": self.model_id,
            "region": self.region_name,
        }
