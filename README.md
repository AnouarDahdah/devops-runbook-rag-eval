@'
# DevOps Runbook RAG Evaluation & Cost Telemetry Lab

An end-to-end **Retrieval-Augmented Generation (RAG)** prototype, evaluation harness, security guardrail suite, and FinOps cost-reporting lab built around IT/DevOps incident runbooks (such as Kubernetes `CrashLoopBackOff`, PostgreSQL/RDS connection exhaustion, Nginx, S3, and Lambda workflows). Designed to run locally at **$0 cost** with zero external API keys required, while providing pluggable interfaces for **FastAPI**, **AWS Lambda (`dry_run`)**, **Pinecone**, **Qdrant**, and **AWS (`boto3`)** integrations.

## Key Capabilities

* **Runbook Ingestion & Chunking (`src/ingestion/chunker.py`):** Parses Markdown runbooks with metadata frontmatter (`doc_id`, `service`, `severity`, `owner`) and splits content by `##` sections with configurable chunk size and overlap.
* **Vector & Hybrid Retrieval (`src/ingestion/vector_store.py`, `src/retrieval_llm/hybrid_retriever.py`, `src/rag/pinecone_store.py`):** Combines dense vector search and TF-IDF lexical retrieval via Reciprocal Rank Fusion (`RRF`), supports metadata filtering, validates vector dimensions, and includes a zero-cost `dry_run` / local fallback mode alongside Pinecone and Qdrant support.
* **Security Guardrails & Diagnostics (`src/retrieval_llm/guardrails.py`, `src/rag/rag_diagnostics.py`):** Screens queries for prompt injection and unsafe patterns before retrieval/generation, and diagnoses whether failures stem from retrieval misses, over-abstention, ungrounded answers, or high latency.
* **Prompt Versioning & Synthetic Evaluation (`src/retrieval_llm/prompts.py`, `src/synthetic_data/generator.py`, `src/evaluation/evaluator.py`, `src/evaluation/plots.py`):** Compares prompt templates (e.g., `v1_concise` vs. `v2_grounded_strict`) and retrieval modes across synthetic QA datasets, computing `Hit@k`, `MRR@k`, `grounded_or_safe_rate`, latency statistics (`mean`, `std`, `p95`), token counts, and PNG charts under `reports/charts/`.
* **Cost Telemetry, API & Serverless Adapters (`src/telemetry/`, `src/api/`, `src/aws_integrations/`):** Estimates per-query and projected monthly LLM/AWS costs by service, exposes HTTP endpoints via FastAPI, and provides a `lambda_handler` adapter supporting local `dry_run` execution.

## Repository Structure

```text
devops-runbook-rag-eval/
├── data/
│   ├── sample_docs/           # Sample Markdown runbooks
│   └── real_eval_qa.jsonl     # Evaluation Q&A dataset
├── docs/                      # Architecture, AWS & Jira/Confluence governance docs
├── infra/terraform/           # Infrastructure-as-Code skeleton
├── reports/charts/            # Generated evaluation & cost PNG charts
├── src/
│   ├── api/                   # FastAPI service layer
│   ├── aws_integrations/      # AWS client & Lambda handler (dry_run supported)
│   ├── evaluation/            # Metrics, statistical summary & chart generation
│   ├── ingestion/             # Runbook chunking & vector store indexing
│   ├── rag/                   # Pinecone store, dataset ingestion & RAG diagnostics
│   ├── retrieval_llm/         # Guardrails, hybrid retriever, prompts & RAG pipeline
│   ├── synthetic_data/        # Synthetic QA dataset generation
│   └── telemetry/             # Token, latency & monthly/service cost reporting
└── tests/                     # pytest unit and integration test suite
