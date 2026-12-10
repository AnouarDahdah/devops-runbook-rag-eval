from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import os


@dataclass
class BedrockConverseResult:
    text: str
    input_tokens: int
    output_tokens: int
    model_id: str
    region: str
    mode: str


class AWSGenAIClient:
    """
    Wraps Amazon Bedrock (converse), Amazon S3, and AWS Cost Explorer via boto3.
    Defaults to dry_run=True so it runs with zero AWS credentials or API keys.
    Set dry_run=False when AWS credentials/IAM role are configured.
    """

    def __init__(
        self,
        region: Optional[str] = None,
        model_id: str = "amazon.nova-lite-v1:0",
        dry_run: bool = True,
    ):
        self.region = region or os.getenv("AWS_REGION", "eu-central-1")
        self.model_id = model_id
        self.dry_run = dry_run

    def converse(self, prompt: str, system_prompt: str = "", max_tokens: int = 300) -> BedrockConverseResult:
        if self.dry_run:
            est_in = max(1, len(prompt) // 4)
            est_out = min(max_tokens, 64)
            return BedrockConverseResult(
                text=f"[DRY-RUN Bedrock {self.model_id}] Grounded response for prompt ({len(prompt)} chars).",
                input_tokens=est_in,
                output_tokens=est_out,
                model_id=self.model_id,
                region=self.region,
                mode="dry_run",
            )

        import boto3

        client = boto3.client("bedrock-runtime", region_name=self.region)
        kwargs: Dict[str, Any] = {
            "modelId": self.model_id,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": 0.1},
        }
        if system_prompt:
            kwargs["system"] = [{"text": system_prompt}]

        resp = client.converse(**kwargs)
        text = resp["output"]["message"]["content"][0]["text"]
        usage = resp.get("usage", {})
        return BedrockConverseResult(
            text=text,
            input_tokens=int(usage.get("inputTokens", 0)),
            output_tokens=int(usage.get("outputTokens", 0)),
            model_id=self.model_id,
            region=self.region,
            mode="live_boto3",
        )

    def upload_artifact(self, local_path: str, bucket: str, key: str) -> Dict[str, Any]:
        if self.dry_run:
            return {"mode": "dry_run", "bucket": bucket, "key": key, "local_path": local_path}

        import boto3

        s3 = boto3.client("s3", region_name=self.region)
        s3.upload_file(Filename=local_path, Bucket=bucket, Key=key)
        return {"mode": "live_boto3", "bucket": bucket, "key": key, "local_path": local_path}

    def get_daily_costs_by_service(self, start_date: str, end_date: str) -> List[Dict[str, Any]]:
        if self.dry_run:
            return [
                {"date": start_date, "service": "Amazon Bedrock", "amount_usd": 0.42, "mode": "dry_run"},
                {"date": start_date, "service": "Amazon Elastic Container Service", "amount_usd": 1.15, "mode": "dry_run"},
                {"date": start_date, "service": "Amazon Simple Storage Service", "amount_usd": 0.05, "mode": "dry_run"},
            ]

        import boto3

        ce = boto3.client("ce", region_name="us-east-1")
        resp = ce.get_cost_and_usage(
            TimePeriod={"Start": start_date, "End": end_date},
            Granularity="DAILY",
            Metrics=["UnblendedCost"],
            GroupBy=[{"Type": "DIMENSION", "Key": "SERVICE"}],
        )
        rows: List[Dict[str, Any]] = []
        for day in resp.get("ResultsByTime", []):
            d = day["TimePeriod"]["Start"]
            for grp in day.get("Groups", []):
                amt = float(grp["Metrics"]["UnblendedCost"]["Amount"])
                if amt > 0:
                    rows.append({"date": d, "service": grp["Keys"][0], "amount_usd": round(amt, 4), "mode": "live_boto3"})
        return rows
