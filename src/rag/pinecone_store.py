from dataclasses import dataclass
import math
import os
from typing import Any


@dataclass
class VectorChunkRecord:
    chunk_id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any]


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class PineconeRunbookStore:
    """Pinecone vector store wrapper with safe local/dry-run mode ($0)."""

    def __init__(
        self,
        index_name: str = "devops-runbook-rag",
        dimension: int = 384,
        cloud: str = "aws",
        region: str = "eu-central-1",
        metric: str = "cosine",
        api_key: str | None = None,
        dry_run: bool | None = None,
    ) -> None:
        self.index_name = index_name
        self.dimension = dimension
        self.cloud = cloud
        self.region = region
        self.metric = metric
        self.api_key = api_key if api_key is not None else os.getenv("PINECONE_API_KEY", "")

        if dry_run is None:
            env_dry = os.getenv("PINECONE_DRY_RUN", "").strip().lower()
            self.dry_run = env_dry in {"1", "true", "yes"} or not bool(self.api_key)
        else:
            self.dry_run = dry_run or not bool(self.api_key)

        self._local_records: dict[str, VectorChunkRecord] = {}
        self._index = None

        if not self.dry_run:
            self._init_pinecone_index()

    def _init_pinecone_index(self) -> None:
        try:
            from pinecone import Pinecone, ServerlessSpec  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Pinecone SDK not installed. Install with: pip install pinecone"
            ) from exc

        client = Pinecone(api_key=self.api_key)
        existing_indexes = {idx["name"] for idx in client.list_indexes()}
        if self.index_name not in existing_indexes:
            client.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric=self.metric,
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )
        self._index = client.Index(self.index_name)

    def _validate_dimension(self, vector: list[float]) -> None:
        if len(vector) != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: got {len(vector)}, expected {self.dimension}"
            )

    def upsert_records(self, records: list[VectorChunkRecord]) -> dict[str, Any]:
        for rec in records:
            self._validate_dimension(rec.embedding)

        if self.dry_run:
            for rec in records:
                self._local_records[rec.chunk_id] = rec
            return {
                "mode": "dry_run_local",
                "upserted_count": len(records),
                "index_name": self.index_name,
            }

        payload = []
        for rec in records:
            meta = dict(rec.metadata)
            meta["text"] = rec.text
            payload.append((rec.chunk_id, rec.embedding, meta))

        self._index.upsert(vectors=payload)
        return {
            "mode": "pinecone",
            "upserted_count": len(records),
            "index_name": self.index_name,
        }

    def query(
        self,
        query_vector: list[float],
        top_k: int = 3,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        self._validate_dimension(query_vector)
        if top_k <= 0:
            return []

        if self.dry_run:
            scored: list[tuple[float, VectorChunkRecord]] = []
            for rec in self._local_records.values():
                if metadata_filter:
                    if not all(rec.metadata.get(k) == v for k, v in metadata_filter.items()):
                        continue
                score = _cosine_similarity(query_vector, rec.embedding)
                scored.append((score, rec))

            scored.sort(key=lambda item: item[0], reverse=True)
            return [
                {
                    "chunk_id": rec.chunk_id,
                    "score": round(score, 4),
                    "text": rec.text,
                    "metadata": rec.metadata,
                }
                for score, rec in scored[:top_k]
            ]

        res = self._index.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
            filter=metadata_filter,
        )
        matches = res.get("matches", []) if isinstance(res, dict) else getattr(res, "matches", [])
        formatted: list[dict[str, Any]] = []
        for m in matches:
            meta = dict(m.get("metadata", {}) if isinstance(m, dict) else (getattr(m, "metadata", {}) or {}))
            text = meta.pop("text", "")
            formatted.append(
                {
                    "chunk_id": m.get("id") if isinstance(m, dict) else getattr(m, "id", ""),
                    "score": round(float(m.get("score", 0.0) if isinstance(m, dict) else getattr(m, "score", 0.0)), 4),
                    "text": text,
                    "metadata": meta,
                }
            )
        return formatted
