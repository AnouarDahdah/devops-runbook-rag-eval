# Jira & Confluence Governance Templates

## 1. Jira Story / GenAI Experiment Ticket Template
- **Summary:** [RAG/Eval] <Short description of retrieval, prompt, or cost change>
- **Context / Problem:** <Incident pattern, metric bottleneck, or AWS cost driver>
- **Scope & Owners:** <AI/ML, Backend/API, DevOps/AWS, Runbook Owner>
- **Acceptance Criteria:**
  - Evaluation run completed on synthetic + edge-case dataset (`Hit@k`, `MRR@k`, safety/abstention rate)
  - Latency (`p95`) and estimated token/AWS cost impact documented
  - Guardrails and error handling verified (`pytest` passing)

## 2. Confluence Technical & Functional Evaluation Note
- **Functional Summary:** What changes for end users/operators, supported workflows, and fallback/abstention behavior.
- **Technical Architecture:** Chunking strategy, retrieval mode (`dense` / `lexical` / `hybrid`), prompt version, and AWS components.
- **Metrics & Cost Report:** Benchmark comparison table, key failure slices, and monthly AWS cost projection.
- **Next Steps & Risks:** Open Jira items, dependencies, and mitigation actions.
