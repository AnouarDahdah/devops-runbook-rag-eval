# Technical, Governance & AWS Mapping Notes

## 1. Functional & Technical Overview
- **Goal:** Provide IT/DevOps teams with grounded answers from operational runbooks while measuring retrieval accuracy, safety/abstention, latency, and token/compute cost.
- **Pipeline stages:**
  1. Ingestion & chunking (`src/ingestion/chunker.py`): extracts YAML metadata (`doc_id`, `service`, `severity`, `owner`) and splits Markdown sections.
  2. Vector indexing & search (`src/ingestion/vector_store.py`): indexes chunks into Qdrant with optional metadata filters.
  3. Prompting & generation (`src/retrieval_llm/`): versioned prompts (`v1_concise`, `v2_grounded_strict`) with token/cost telemetry (`src/telemetry/cost_tracker.py`).
  4. Synthetic dataset & evaluation (`src/synthetic_data/`, `src/evaluation/`): generates answerable and unanswerable test cases and computes hit rate, safety rate, latency percentiles, and cost metrics.

## 2. How This Maps to AWS (Zero-Key Local Prototype -> AWS)
- **LLM & Embeddings:** Replace local/mock providers with **Amazon Bedrock** (e.g., Claude/Nova/Titan models) behind a provider interface.
- **Vector Store:** Run **Qdrant** on Amazon EC2/ECS or use **Amazon OpenSearch Serverless** / **pgvector on Amazon RDS**.
- **Container & Microservices Execution:** Package ingestion, API/RAG service, and scheduled evaluation jobs as containers on **Amazon ECS Fargate** or **EKS**, with runbooks stored in **Amazon S3**.
- **AWS Cost Monitoring & Reporting:**
  - Tag AWS resources by `project`, `environment` (`dev`/`prod`), `service`, and `owner` (matching runbook metadata).
  - Track token/request volume alongside **AWS Cost Explorer**, **AWS Budgets** (alerts before thresholds are breached), and **CloudWatch** metrics/logs for periodic stakeholder reports.

## 3. Delivery & Governance Workflow (Jira / Confluence)
- **Confluence:** Maintain functional specs, runbook authoring standards, evaluation benchmark reports, and architectural decision records (ADRs).
- **Jira:** Track epics/stories across data/runbook owners, ML/GenAI engineers, and DevOps/platform teams—linking prompt/retrieval experiments and cost-optimization tasks to measurable acceptance criteria.
