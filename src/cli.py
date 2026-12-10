import argparse
import json
from pathlib import Path

from src.ingestion.chunker import load_runbooks_from_dir
from src.ingestion.vector_store import RunbookVectorStore
from src.retrieval_llm.rag_pipeline import RunbookRAGPipeline
from src.synthetic_data.generator import generate_synthetic_qa_dataset, save_dataset_jsonl
from src.evaluation.evaluator import evaluate_dataset
from src.evaluation.plots import generate_evaluation_plots
from src.telemetry.aws_cost_report import build_cost_breakdown_report


def main() -> None:
    parser = argparse.ArgumentParser(description="DevOps Runbook RAG Eval & Cost CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Generate synthetic QA, compare variants, and plot graphs")
    p_eval.add_argument("--docs-dir", default="data/sample_docs")
    p_eval.add_argument("--out-dataset", default="data/synthetic_qa.jsonl")
    p_eval.add_argument("--top-k", type=int, default=2)
    p_eval.add_argument("--charts-dir", default="reports/charts")

    args = parser.parse_args()

    if args.command == "eval":
        chunks = load_runbooks_from_dir(Path(args.docs_dir))
        rows = generate_synthetic_qa_dataset(chunks)
        save_dataset_jsonl(rows, Path(args.out_dataset))

        store = RunbookVectorStore(path=":memory:")
        try:
            indexed = store.index_chunks(chunks)
            rag = RunbookRAGPipeline(store, chunks=chunks)

            _, s_v1_dense = evaluate_dataset(
                rag, rows, prompt_version="v1_concise", top_k=args.top_k, retrieval_mode="dense"
            )
            _, s_v2_dense = evaluate_dataset(
                rag, rows, prompt_version="v2_grounded_strict", top_k=args.top_k, retrieval_mode="dense"
            )
            df_v2_hybrid, s_v2_hybrid = evaluate_dataset(
                rag, rows, prompt_version="v2_grounded_strict", top_k=args.top_k, retrieval_mode="hybrid"
            )

            summaries = [s_v1_dense, s_v2_dense, s_v2_hybrid]
            chart_paths = generate_evaluation_plots(
                summaries=summaries,
                latest_df=df_v2_hybrid,
                output_dir=Path(args.charts_dir),
            )
            cost_report = build_cost_breakdown_report(df_v2_hybrid)

            print(
                json.dumps(
                    {
                        "indexed_chunks": indexed,
                        "synthetic_rows": len(rows),
                        "comparisons": summaries,
                        "cost_report": cost_report,
                        "charts_generated": chart_paths,
                    },
                    indent=2,
                )
            )
        finally:
            store.close()


if __name__ == "__main__":
    main()
