import hashlib
import re
from typing import List, Dict, Any, Optional
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

from src.ingestion.chunker import Chunk


class LocalHashEmbedder:
    """
    Lightweight, zero-API-key embedding generator using token hashing + L2 normalization.
    Includes bigrams/subwords so technical terms like 'oomkilled' match 'oom' and 'killed'.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _features(self, text: str) -> List[str]:
        words = re.findall(r"[a-z0-9_]+", text.lower())
        feats: List[str] = list(words)
        for w in words:
            if len(w) >= 6:
                feats.append(w[:4])
                feats.append(w[-4:])
        for i in range(len(words) - 1):
            feats.append(f"{words[i]}_{words[i+1]}")
        return feats

    def embed_text(self, text: str) -> List[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        feats = self._features(text)
        if not feats:
            vec[0] = 1.0
            return vec.tolist()

        for feat in feats:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            vec[idx] += sign

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_text(t) for t in texts]


class RunbookVectorStore:
    def __init__(
        self,
        collection_name: str = "devops_runbooks",
        path: str = ".qdrant_data",
        dim: int = 384,
    ):
        self.collection_name = collection_name
        self.dim = dim
        self._closed = False
        self.embedder = LocalHashEmbedder(dim=dim)
        self.client = QdrantClient(path=path)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            local_adapter = getattr(self.client, "_client", None)
            portalocker_obj = getattr(local_adapter, "_flock", None)
            if portalocker_obj is not None and hasattr(portalocker_obj, "release"):
                portalocker_obj.release()
        except Exception:
            pass
        try:
            self.client.close()
        except Exception:
            pass

    def __enter__(self) -> "RunbookVectorStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def recreate_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
        )

    def index_chunks(self, chunks: List[Chunk]) -> int:
        self.recreate_collection()
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        vectors = self.embedder.embed_texts(texts)

        points: List[PointStruct] = []
        for idx, (chunk, vec) in enumerate(zip(chunks, vectors), start=1):
            payload: Dict[str, Any] = {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                **chunk.metadata,
            }
            points.append(PointStruct(id=idx, vector=vec, payload=payload))

        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search(
        self,
        query: str,
        top_k: int = 3,
        service: Optional[str] = None,
        severity: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query_vec = self.embedder.embed_text(query)

        must_conditions = []
        if service:
            must_conditions.append(
                FieldCondition(key="service", match=MatchValue(value=service))
            )
        if severity:
            must_conditions.append(
                FieldCondition(key="severity", match=MatchValue(value=severity))
            )

        query_filter = Filter(must=must_conditions) if must_conditions else None

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: List[Dict[str, Any]] = []
        for pt in response.points:
            payload = pt.payload or {}
            results.append(
                {
                    "score": float(pt.score),
                    "chunk_id": payload.get("chunk_id"),
                    "service": payload.get("service"),
                    "severity": payload.get("severity"),
                    "section": payload.get("section"),
                    "source_file": payload.get("source_file"),
                    "text": payload.get("text", ""),
                }
            )
        return results
