from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.ingestion.chunker import Chunk
from src.ingestion.vector_store import RunbookVectorStore


class HybridRunbookRetriever:
    """
    Combines dense vector search (Qdrant) with TF-IDF lexical similarity via
    Reciprocal Rank Fusion (RRF): score = sum(1 / (k + rank_i)).
    """

    def __init__(
        self,
        vector_store: RunbookVectorStore,
        chunks: List[Chunk],
        rrf_k: int = 60,
        dense_weight: float = 0.6,
        lexical_weight: float = 0.4,
    ):
        self.vector_store = vector_store
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.lexical_weight = lexical_weight

        self._chunk_by_id: Dict[str, Chunk] = {c.chunk_id: c for c in chunks}
        self._corpus_ids: List[str] = [c.chunk_id for c in chunks]
        self._corpus_texts: List[str] = [c.text for c in chunks]

        if self._corpus_texts:
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            self._tfidf_matrix = self._vectorizer.fit_transform(self._corpus_texts)
        else:
            self._vectorizer = None
            self._tfidf_matrix = None

    def retrieve(
        self,
        query: str,
        top_k: int = 2,
        service: Optional[str] = None,
        severity: Optional[str] = None,
        mode: str = "hybrid",
    ) -> List[Dict[str, Any]]:
        candidate_limit = max(top_k * 3, 6)
        dense_hits = self.vector_store.search(
            query=query,
            top_k=candidate_limit,
            service=service,
            severity=severity,
        )

        if mode == "dense":
            return dense_hits[:top_k]

        # Lexical TF-IDF scores filtered by metadata if requested
        lexical_scores: Dict[str, float] = {}
        if self._vectorizer is not None and self._tfidf_matrix is not None and len(self._corpus_ids) > 0:
            q_vec = self._vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
            for cid, sim in zip(self._corpus_ids, sims):
                ch = self._chunk_by_id.get(cid)
                if not ch:
                    continue
                if service and ch.metadata.get("service") != service:
                    continue
                if severity and ch.metadata.get("severity") != severity:
                    continue
                lexical_scores[cid] = float(sim)

        if mode == "lexical":
            ranked_ids = sorted(lexical_scores.keys(), key=lambda x: lexical_scores[x], reverse=True)[:top_k]
            out: List[Dict[str, Any]] = []
            for cid in ranked_ids:
                ch = self._chunk_by_id[cid]
                out.append(
                    {
                        "score": round(lexical_scores[cid], 4),
                        "chunk_id": ch.chunk_id,
                        "service": ch.metadata.get("service"),
                        "severity": ch.metadata.get("severity"),
                        "section": ch.metadata.get("section"),
                        "source_file": ch.metadata.get("source_file"),
                        "text": ch.text,
                    }
                )
            return out

        # Hybrid RRF fusion
        rrf_scores: Dict[str, float] = {}
        payload_by_id: Dict[str, Dict[str, Any]] = {}

        for rank, h in enumerate(dense_hits, start=1):
            cid = h["chunk_id"]
            payload_by_id[cid] = h
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + self.dense_weight * (1.0 / (self.rrf_k + rank))

        ranked_lex = sorted(lexical_scores.items(), key=lambda kv: kv[1], reverse=True)
        for rank, (cid, lex_sim) in enumerate(ranked_lex, start=1):
            if cid not in payload_by_id and cid in self._chunk_by_id:
                ch = self._chunk_by_id[cid]
                payload_by_id[cid] = {
                    "score": lex_sim,
                    "chunk_id": ch.chunk_id,
                    "service": ch.metadata.get("service"),
                    "severity": ch.metadata.get("severity"),
                    "section": ch.metadata.get("section"),
                    "source_file": ch.metadata.get("source_file"),
                    "text": ch.text,
                }
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + self.lexical_weight * (1.0 / (self.rrf_k + rank))

        fused_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]
        fused_results: List[Dict[str, Any]] = []
        max_rrf = max([rrf_scores[i] for i in fused_ids], default=1.0) or 1.0
        for cid in fused_ids:
            item = dict(payload_by_id[cid])
            # Normalize RRF score to [0, 1] scale for readable reporting
            item["score"] = float(np.clip(rrf_scores[cid] / max_rrf, 0.0, 1.0))
            fused_results.append(item)

        return fused_results
