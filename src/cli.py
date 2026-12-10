import argparse
import json
from pathlib import Path

from src.ingestion.chunker import load_runbooks_from_dir
from src.ingestion.vector_store import RunbookVectorStore
from src.retrieval_llm.rag_pipeline import RunbookRAGPipeline
from src.synthetic_data.generator import generate_synthetic_qa_dataset, save_dataset_jsonl
from src.evaluation.evaluator import evaluate_dataset
from src.telemetry.aws_cost_report import build_cost_breakdown_report


def main() -> None:
    parser = argparse.ArgumentParser(description="DevOps Runbook RAG Eval & Cost CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Generate synthetic QA and run prompt evaluation")
    p_eval.add_argument("--docs-dir", default="data/sample_docs")
    p_eval.add_argument("--out-dataset", default="data/synthetic_qa.jsonl")
    p_eval.add_argument("--prompt-version", default="v2_grounded_strict")
    p_eval.add_argument("--top-k", type=int, default=2)

    args = parser.parse_args()

    if args.command == "eval":
        chunks = load_runbooks_from_dir(Path(args.docs_dir))
        rows = generate_synthetic_qa_dataset(chunks)
        save_dataset_jsonl(rows, Path(args.out_dataset))

        store = RunbookVectorStore(path=":memory:")
        try:
            indexed = store.index_chunks(chunks)
            rag = RunbookRAGPipeline(store)
            df, summary = evaluate_dataset(
                rag,
                rows,
                prompt_version=args.prompt_version,
                top_k=args.top_k,
            )
            cost_report = build_cost_breakdown_report(df)
            print(json.dumps({
                "indexed_chunks": indexed,
                "synthetic_rows": len(rows),
                "evaluation_summary": summary,
                "cost_report": cost_report,
            }, indent=2))
        finally:
            store.close()


if __name__ == "__main__":
    main()
