from pathlib import Path
from typing import List, Dict, Any
import matplotlib.pyplot as plt
import pandas as pd


def generate_evaluation_plots(
    summaries: List[Dict[str, Any]],
    latest_df: pd.DataFrame,
    output_dir: Path = Path("reports/charts"),
) -> List[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[str] = []

    if not summaries:
        return saved_paths

    labels = [
        f"{s.get('prompt_version')} ({s.get('retrieval_mode', 'hybrid')})"
        for s in summaries
    ]
    hit_rates = [s.get("answerable_hit_at_k", 0.0) for s in summaries]
    mrr_rates = [s.get("mrr_at_k", 0.0) for s in summaries]
    safe_rates = [s.get("grounded_or_safe_rate", 0.0) for s in summaries]

    # 1. Quality Metrics Chart (Hit@k, MRR@k, Grounded/Safe Rate)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(labels))
    width = 0.25
    ax.bar([i - width for i in x], hit_rates, width=width, label="Hit@k")
    ax.bar(x, mrr_rates, width=width, label="MRR@k")
    ax.bar([i + width for i in x], safe_rates, width=width, label="Grounded/Safe Rate")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_title("RAG Retrieval & Safety Metrics Across Configurations")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p1 = output_dir / "quality_metrics.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Cost vs. P95 Latency Chart
    mean_costs_1k = [s.get("mean_cost_per_query_usd", 0.0) * 1000.0 for s in summaries]
    p95_latencies = [s.get("latency_p95_ms", 0.0) for s in summaries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
    ax1.bar(labels, mean_costs_1k)
    ax1.set_title("Est. Cost per 1,000 Queries (USD)")
    ax1.set_ylabel("USD / 1k queries")
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.bar(labels, p95_latencies)
    ax2.set_title("P95 Latency (ms)")
    ax2.set_ylabel("Milliseconds (ms)")
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    p2 = output_dir / "cost_and_latency.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. Cost & Token Breakdown by Service from latest evaluation DataFrame
    if latest_df is not None and not latest_df.empty and "service" in latest_df.columns:
        svc_df = (
            latest_df.groupby("service", dropna=False)["estimated_cost_usd"]
            .sum()
            .reset_index()
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(svc_df["service"].astype(str), svc_df["estimated_cost_usd"])
        ax.set_title("Estimated Evaluation Cost by Service")
        ax.set_xlabel("Service")
        ax.set_ylabel("Total Est. Cost (USD)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        p3 = output_dir / "service_cost_breakdown.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved_paths.append(str(p3))

    return saved_paths
