import pytest
from src.rag.pinecone_store import PineconeRunbookStore, VectorChunkRecord


def test_dry_run_upsert_and_query():
    store = PineconeRunbookStore(dimension=3, dry_run=True)
    res = store.upsert_records(
        [
            VectorChunkRecord(
                chunk_id="nginx_502#c1",
                text="Restart upstream when 502 occurs.",
                embedding=[0.9, 0.1, 0.0],
                metadata={"doc_id": "runbook_nginx"},
            ),
            VectorChunkRecord(
                chunk_id="s3_iam#c1",
                text="Check bucket policy.",
                embedding=[0.0, 0.9, 0.1],
                metadata={"doc_id": "runbook_s3"},
            ),
        ]
    )
    assert res["upserted_count"] == 2
    hits = store.query([0.88, 0.12, 0.0], top_k=1, metadata_filter={"doc_id": "runbook_nginx"})
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "nginx_502#c1"


def test_dimension_mismatch_raises():
    store = PineconeRunbookStore(dimension=3, dry_run=True)
    with pytest.raises(ValueError):
        store.query([0.1, 0.2], top_k=1)
