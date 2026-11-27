"""Persistence for the local float32 embedding index."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, func, select

from structured_math_retrieval.db.repositories.base import Repository
from structured_math_retrieval.db.schema import DocumentEmbedding, QueryEmbeddingCache
from structured_math_retrieval.retrieval.chunks import RetrievalChunk


@dataclass(frozen=True)
class StoredEmbedding:
    chunk: RetrievalChunk
    vector: list[float]
    model: str
    dimensions: int
    index_version: str


@dataclass(frozen=True)
class RawStoredEmbedding:
    """Embedding metadata plus its packed float32 vector.

    Batch evaluation deliberately keeps vectors packed until NumPy builds the
    matrix.  Expanding thousands of 4096-dimensional rows into Python floats
    consumes far more memory and repeats work for every query.
    """

    chunk: RetrievalChunk
    vector: bytes
    model: str
    dimensions: int
    index_version: str


@dataclass(frozen=True)
class CachedQueryEmbedding:
    query_hash: str
    vector: tuple[float, ...]


class DocumentEmbeddingRepository(Repository):
    async def replace_for_book(
        self,
        *,
        book_id: str,
        records: list[StoredEmbedding],
        index_version: str,
    ) -> int:
        async with self._session() as session:
            await session.execute(
                delete(DocumentEmbedding).where(
                    DocumentEmbedding.book_id == book_id,
                    DocumentEmbedding.index_version == index_version,
                )
            )
            for record in records:
                if record.chunk.book_id != book_id:
                    raise ValueError("embedding chunk belongs to another book")
                if len(record.vector) != record.dimensions:
                    raise ValueError("vector dimension does not match record dimensions")
                session.add(_to_row(record))
            await session.commit()
        return len(records)

    async def list_for_book(self, *, book_id: str, index_version: str) -> list[StoredEmbedding]:
        query = (
            select(DocumentEmbedding)
            .where(
                DocumentEmbedding.book_id == book_id,
                DocumentEmbedding.index_version == index_version,
            )
            .order_by(DocumentEmbedding.chunk_id)
        )
        async with self._session() as session:
            rows = list((await session.execute(query)).scalars().all())
        return [_from_row(row) for row in rows]

    async def list_raw_for_book(self, *, book_id: str, index_version: str) -> list[RawStoredEmbedding]:
        query = (
            select(DocumentEmbedding)
            .where(
                DocumentEmbedding.book_id == book_id,
                DocumentEmbedding.index_version == index_version,
            )
            .order_by(DocumentEmbedding.chunk_id)
        )
        async with self._session() as session:
            rows = list((await session.execute(query)).scalars().all())
        return [_from_raw_row(row) for row in rows]

    async def count(self, *, book_id: str, index_version: str) -> int:
        query = (
            select(func.count())
            .select_from(DocumentEmbedding)
            .where(
                DocumentEmbedding.book_id == book_id,
                DocumentEmbedding.index_version == index_version,
            )
        )
        async with self._session() as session:
            return int((await session.execute(query)).scalar_one())

    async def upsert_batch(
        self,
        *,
        book_id: str,
        records: list[StoredEmbedding],
        index_version: str,
    ) -> int:
        chunk_ids = [record.chunk.id for record in records]
        async with self._session() as session:
            if chunk_ids:
                await session.execute(
                    delete(DocumentEmbedding).where(
                        DocumentEmbedding.book_id == book_id,
                        DocumentEmbedding.index_version == index_version,
                        DocumentEmbedding.chunk_id.in_(chunk_ids),
                    )
                )
            for record in records:
                if record.chunk.book_id != book_id or record.index_version != index_version:
                    raise ValueError("embedding batch identity mismatch")
                session.add(_to_row(record))
            await session.commit()
        return len(records)

    async def delete_version(self, *, book_id: str, index_version: str) -> None:
        async with self._session() as session:
            await session.execute(
                delete(DocumentEmbedding).where(
                    DocumentEmbedding.book_id == book_id,
                    DocumentEmbedding.index_version == index_version,
                )
            )
            await session.commit()

    async def get_query_embeddings(
        self,
        *,
        model: str,
        dimensions: int,
        query_hashes: list[str],
    ) -> dict[str, tuple[float, ...]]:
        if not query_hashes:
            return {}
        query = select(QueryEmbeddingCache).where(
            QueryEmbeddingCache.model == model,
            QueryEmbeddingCache.dimensions == dimensions,
            QueryEmbeddingCache.query_hash.in_(query_hashes),
        )
        now = datetime.now(UTC)
        async with self._session() as session:
            rows = list((await session.execute(query)).scalars().all())
            output: dict[str, tuple[float, ...]] = {}
            for row in rows:
                if len(row.vector) != dimensions * 4:
                    continue
                output[row.query_hash] = struct.unpack(f"<{dimensions}f", row.vector)
                row.use_count += 1
                row.last_used_at = now
            if rows:
                await session.commit()
        return output

    async def put_query_embeddings(
        self,
        *,
        model: str,
        dimensions: int,
        records: list[CachedQueryEmbedding],
    ) -> None:
        if not records:
            return
        hashes = [record.query_hash for record in records]
        async with self._session() as session:
            existing = {
                row.query_hash: row
                for row in (
                    await session.execute(
                        select(QueryEmbeddingCache).where(
                            QueryEmbeddingCache.model == model,
                            QueryEmbeddingCache.dimensions == dimensions,
                            QueryEmbeddingCache.query_hash.in_(hashes),
                        )
                    )
                )
                .scalars()
                .all()
            }
            now = datetime.now(UTC)
            for record in records:
                if len(record.vector) != dimensions:
                    raise ValueError("query embedding dimension mismatch")
                packed = struct.pack(f"<{dimensions}f", *record.vector)
                row = existing.get(record.query_hash)
                if row is None:
                    session.add(
                        QueryEmbeddingCache(
                            model=model,
                            dimensions=dimensions,
                            query_hash=record.query_hash,
                            vector=packed,
                            use_count=0,
                            last_used_at=now,
                        )
                    )
                else:
                    row.vector = packed
                    row.last_used_at = now
            await session.commit()


def _to_row(record: StoredEmbedding) -> DocumentEmbedding:
    chunk = record.chunk
    metadata: dict[str, Any] = {
        "raw_text": chunk.raw_text,
        "label": chunk.label,
        "block_type": chunk.block_type.value,
        "heading_path": chunk.heading_path,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "part_index": chunk.part_index,
        "part_count": chunk.part_count,
    }
    from hashlib import sha256

    return DocumentEmbedding(
        book_id=chunk.book_id,
        chunk_id=chunk.id,
        block_ids=chunk.block_ids,
        chunk_text=chunk.text,
        metadata_json=metadata,
        text_hash=sha256(chunk.text.encode()).hexdigest(),
        model=record.model,
        dimensions=record.dimensions,
        index_version=record.index_version,
        vector=struct.pack(f"<{len(record.vector)}f", *record.vector),
    )


def _from_row(row: DocumentEmbedding) -> StoredEmbedding:
    raw = _from_raw_row(row)
    vector = list(struct.unpack(f"<{row.dimensions}f", row.vector))
    return StoredEmbedding(
        chunk=raw.chunk,
        vector=vector,
        model=raw.model,
        dimensions=raw.dimensions,
        index_version=raw.index_version,
    )


def _from_raw_row(row: DocumentEmbedding) -> RawStoredEmbedding:
    metadata = row.metadata_json
    return RawStoredEmbedding(
        chunk=RetrievalChunk(
            id=row.chunk_id,
            book_id=row.book_id,
            block_ids=row.block_ids,
            text=row.chunk_text,
            raw_text=metadata.get("raw_text"),
            label=metadata.get("label"),
            block_type=metadata["block_type"],
            heading_path=metadata.get("heading_path", []),
            page_start=metadata["page_start"],
            page_end=metadata["page_end"],
            part_index=metadata.get("part_index", 0),
            part_count=metadata.get("part_count", 1),
        ),
        vector=row.vector,
        model=row.model,
        dimensions=row.dimensions,
        index_version=row.index_version,
    )
