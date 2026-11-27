from __future__ import annotations

import pytest

from structured_math_retrieval.db.repositories.embeddings import (
    CachedQueryEmbedding,
    DocumentEmbeddingRepository,
    StoredEmbedding,
)
from structured_math_retrieval.models.document import BlockType
from structured_math_retrieval.retrieval.chunks import RetrievalChunk


@pytest.mark.asyncio
async def test_embedding_repository_round_trip(session_factory) -> None:
    chunk = RetrievalChunk(
        id="chunk-1",
        book_id="book-1",
        block_ids=["block-1"],
        text="Lemma 1.1\nA implies B",
        label="Lemma 1.1",
        block_type=BlockType.LEMMA,
        heading_path=["Chapter 1"],
        page_start=3,
        page_end=3,
    )
    record = StoredEmbedding(
        chunk=chunk,
        vector=[0.0, 0.6, 0.8],
        model="Qwen/Qwen3-Embedding-8B",
        dimensions=3,
        index_version="v1-test",
    )
    repo = DocumentEmbeddingRepository(session_factory)

    assert await repo.replace_for_book(book_id="book-1", records=[record], index_version="v1-test") == 1
    stored = await repo.list_for_book(book_id="book-1", index_version="v1-test")
    raw = await repo.list_raw_for_book(book_id="book-1", index_version="v1-test")

    assert len(stored) == 1
    assert stored[0].chunk == chunk
    assert stored[0].vector == pytest.approx(record.vector)
    assert len(raw) == 1
    assert raw[0].chunk == chunk
    assert len(raw[0].vector) == 3 * 4


@pytest.mark.asyncio
async def test_embedding_repository_rejects_wrong_dimension(session_factory) -> None:
    repo = DocumentEmbeddingRepository(session_factory)
    chunk = RetrievalChunk(
        id="chunk",
        book_id="book",
        block_ids=["block"],
        text="text",
        block_type=BlockType.PARAGRAPH,
        page_start=1,
        page_end=1,
    )
    bad = StoredEmbedding(
        chunk=chunk,
        vector=[1.0],
        model="m",
        dimensions=2,
        index_version="v",
    )

    with pytest.raises(ValueError, match="dimension"):
        await repo.replace_for_book(book_id="book", records=[bad], index_version="v")


@pytest.mark.asyncio
async def test_query_embedding_cache_round_trip(session_factory) -> None:
    repo = DocumentEmbeddingRepository(session_factory)
    await repo.put_query_embeddings(
        model="model",
        dimensions=3,
        records=[CachedQueryEmbedding(query_hash="hash", vector=(0.0, 0.6, 0.8))],
    )

    cached = await repo.get_query_embeddings(
        model="model",
        dimensions=3,
        query_hashes=["hash", "missing"],
    )

    assert cached["hash"] == pytest.approx((0.0, 0.6, 0.8))
    assert "missing" not in cached
