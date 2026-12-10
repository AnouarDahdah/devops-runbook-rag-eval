from dataclasses import dataclass, asdict
from typing import Dict, Any


# Illustrative model pricing profiles (USD per 1,000 tokens) for cost-trade-off analysis.
# In a real AWS deployment, replace/update these with your exact Amazon Bedrock / endpoint rates.
MODEL_PRICING_PER_1K: Dict[str, Dict[str, float]] = {
    "mock-haiku-equivalent": {"input": 0.00025, "output": 0.00125},
    "mock-sonnet-equivalent": {"input": 0.00300, "output": 0.01500},
}


def estimate_tokens(text: str) -> int:
    """Rough ~4 chars/token estimate for English/technical text without external tokenizers."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class CallTelemetry:
    model_name: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_telemetry(
    model_name: str,
    prompt_version: str,
    prompt_text: str,
    response_text: str,
    latency_ms: float,
) -> CallTelemetry:
    in_tok = estimate_tokens(prompt_text)
    out_tok = estimate_tokens(response_text)
    rates = MODEL_PRICING_PER_1K.get(model_name, {"input": 0.001, "output": 0.002})
    cost = (in_tok / 1000.0) * rates["input"] + (out_tok / 1000.0) * rates["output"]
    return CallTelemetry(
        model_name=model_name,
        prompt_version=prompt_version,
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency_ms=round(latency_ms, 2),
        estimated_cost_usd=round(cost, 8),
    )
