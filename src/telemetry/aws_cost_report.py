from typing import List, Dict, Any
import pandas as pd


def build_cost_breakdown_report(
    eval_df: pd.DataFrame,
    aws_infra_monthly_usd: float = 145.00,
    monthly_query_volume: int = 50_000,
) -> Dict[str, Any]:
    """
    Combines per-query LLM/token telemetry with an illustrative monthly AWS infrastructure
    estimate (e.g., ECS/Fargate + vector DB + S3/CloudWatch) to support periodic cost reporting.
    """
    if eval_df.empty:
        return {
            "mean_query_cost_usd": 0.0,
            "projected_monthly_llm_usd": 0.0,
            "projected_monthly_aws_infra_usd": round(aws_infra_monthly_usd, 2),
            "projected_total_monthly_usd": round(aws_infra_monthly_usd, 2),
            "by_service": [],
        }

    mean_q_cost = float(eval_df["estimated_cost_usd"].mean())
    projected_llm_monthly = mean_q_cost * monthly_query_volume
    total_monthly = projected_llm_monthly + aws_infra_monthly_usd

    by_service_df = (
        eval_df.groupby("service", dropna=False)
        .agg(
            queries=("id", "count"),
            mean_input_tokens=("input_tokens", "mean"),
            mean_output_tokens=("output_tokens", "mean"),
            total_est_cost_usd=("estimated_cost_usd", "sum"),
        )
        .reset_index()
    )

    by_service: List[Dict[str, Any]] = []
    for _, r in by_service_df.iterrows():
        by_service.append(
            {
                "service": str(r["service"]),
                "queries": int(r["queries"]),
                "mean_input_tokens": round(float(r["mean_input_tokens"]), 1),
                "mean_output_tokens": round(float(r["mean_output_tokens"]), 1),
                "total_est_cost_usd": round(float(r["total_est_cost_usd"]), 8),
            }
        )

    return {
        "mean_query_cost_usd": round(mean_q_cost, 8),
        "monthly_query_volume": monthly_query_volume,
        "projected_monthly_llm_usd": round(projected_llm_monthly, 2),
        "projected_monthly_aws_infra_usd": round(aws_infra_monthly_usd, 2),
        "projected_total_monthly_usd": round(total_monthly, 2),
        "by_service": by_service,
    }
