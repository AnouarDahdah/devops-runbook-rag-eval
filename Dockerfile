FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data/ ./data/
COPY src/ ./src/
COPY docs/ ./docs/
COPY tests/ ./tests/

ENV PYTHONPATH=/app

CMD ["python", "-c", "import json; from pathlib import Path; from src.ingestion.chunker import load_runbooks_from_dir; from src.ingestion.vector_store import RunbookVectorStore; from src.retrieval_llm.rag_pipeline import RunbookRAGPipeline; from src.evaluation.evaluator import evaluate_dataset; dataset = [json.loads(l) for l in Path('data/synthetic_qa.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]; chunks = load_runbooks_from_dir(Path('data/sample_docs')); store = RunbookVectorStore(path=':memory:'); store.index_chunks(chunks); rag = RunbookRAGPipeline(store); _, s2 = evaluate_dataset(rag, dataset, prompt_version='v2_grounded_strict', top_k=2); print(s2); store.close()"]
