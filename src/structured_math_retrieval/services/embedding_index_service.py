"""Persistent local semantic index backed by a remote embedding provider."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256

import numpy as np

from structured_math_retrieval.db.repositories.embeddings import (
    CachedQueryEmbedding,
    DocumentEmbeddingRepository,
    RawStoredEmbedding,
    StoredEmbedding,
)
from structured_math_retrieval.db.repositories.textbook_v2 import IndexManifestRepository
from structured_math_retrieval.models.document import DocumentBlock
from structured_math_retrieval.providers.embedding.client import EmbeddingProvider
from structured_math_retrieval.retrieval.chunks import RetrievalChunk, build_retrieval_chunks


@dataclass(frozen=True)
class SemanticChunkHit:
    chunk: RetrievalChunk
    score: float


@dataclass(frozen=True)
class SemanticSearchStats:
    query_count: int
    query_cache_hits: int
    query_cache_misses: int
    matrix_cache_hit: bool
    repository_ms: float
    remote_embedding_ms: float
    matrix_build_ms: float
    scoring_ms: float


@dataclass(frozen=True)
class SemanticSearchBatch:
    hits: list[list[SemanticChunkHit]]
    stats: SemanticSearchStats


class EmbeddingIndexService:
    def __init__(
        self,
        *,
        provider: EmbeddingProvider,
        repository: DocumentEmbeddingRepository,
        model: str,
        dimensions: int,
        instruction: str,
        max_chars: int = 1400,
        overlap_chars: int = 160,
        batch_size: int = 32,
        manifests: IndexManifestRepository | None = None,
    ) -> None:
        self._provider = provider
        self._repository = repository
        self._model = model
        self._dimensions = dimensions
        self._instruction = instruction
        self._max_chars = max_chars
        self._overlap_chars = overlap_chars
        self._batch_size = batch_size
        self._manifests = manifests
        self._matrix_cache: OrderedDict[tuple[str, str], tuple[list[RawStoredEmbedding], np.ndarray, np.ndarray]] = (
            OrderedDict()
        )
        version_material = f"{model}\0{dimensions}\0{max_chars}\0{overlap_chars}\0{instruction}"
        self.index_version = sha256(version_material.encode()).hexdigest()[:24]

    async def index_book(self, *, book_id: str, blocks: list[DocumentBlock]) -> int:
        chunks = build_retrieval_chunks(
            blocks,
            max_chars=self._max_chars,
            overlap_chars=self._overlap_chars,
        )
        if not chunks:
            return await self._repository.replace_for_book(
                book_id=book_id, records=[], index_version=self.index_version
            )
        if self._manifests is None:
            result = await self._provider.embed([chunk.text for chunk in chunks])
            if result.dimensions != self._dimensions:
                raise ValueError("embedding provider returned unexpected dimensions")
            records = [
                StoredEmbedding(
                    chunk=chunk,
                    vector=list(vector),
                    model=result.model,
                    dimensions=result.dimensions,
                    index_version=self.index_version,
                )
                for chunk, vector in zip(chunks, result.vectors, strict=True)
            ]
            return await self._repository.replace_for_book(
                book_id=book_id,
                records=records,
                index_version=self.index_version,
            )

        book_hash = _book_content_hash(blocks)
        version = f"{self.index_version}-{book_hash[:16]}"
        existing = await self._manifests.get(book_id, "embedding", version)
        if existing is not None and existing.status == "ready" and existing.actual_count == len(chunks):
            return existing.actual_count
        cursor = existing.resume_cursor if existing is not None and existing.status == "building" else 0
        if cursor == 0:
            await self._repository.delete_version(book_id=book_id, index_version=version)
        await self._manifests.upsert(
            book_id=book_id,
            asset_type="embedding",
            version=version,
            book_content_hash=book_hash,
            object_schema_version="v2.0.1",
            chunk_version=self.index_version,
            model=self._model,
            dimensions=self._dimensions,
            normalization="cosine_float32",
            status="building",
            expected_count=len(chunks),
            actual_count=cursor,
            resume_cursor=cursor,
            error=None,
        )
        try:
            for start in range(cursor, len(chunks), self._batch_size):
                batch = chunks[start : start + self._batch_size]
                result = await self._provider.embed([chunk.text for chunk in batch])
                if result.dimensions != self._dimensions:
                    raise ValueError("embedding provider returned unexpected dimensions")
                records = [
                    StoredEmbedding(
                        chunk=chunk,
                        vector=list(vector),
                        model=result.model,
                        dimensions=result.dimensions,
                        index_version=version,
                    )
                    for chunk, vector in zip(batch, result.vectors, strict=True)
                ]
                await self._repository.upsert_batch(
                    book_id=book_id,
                    records=records,
                    index_version=version,
                )
                cursor = start + len(batch)
                await self._manifests.upsert(
                    book_id=book_id,
                    asset_type="embedding",
                    version=version,
                    book_content_hash=book_hash,
                    object_schema_version="v2.0.1",
                    chunk_version=self.index_version,
                    model=self._model,
                    dimensions=self._dimensions,
                    normalization="cosine_float32",
                    status="building",
                    expected_count=len(chunks),
                    actual_count=cursor,
                    resume_cursor=cursor,
                    error=None,
                )
        except Exception as exc:
            await self._manifests.upsert(
                book_id=book_id,
                asset_type="embedding",
                version=version,
                book_content_hash=book_hash,
                object_schema_version="v2.0.1",
                chunk_version=self.index_version,
                model=self._model,
                dimensions=self._dimensions,
                normalization="cosine_float32",
                status="failed",
                expected_count=len(chunks),
                actual_count=cursor,
                resume_cursor=cursor,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        actual = await self._repository.count(book_id=book_id, index_version=version)
        if actual != len(chunks):
            raise ValueError(f"embedding index count mismatch: expected {len(chunks)}, got {actual}")
        await self._manifests.upsert(
            book_id=book_id,
            asset_type="embedding",
            version=version,
            book_content_hash=book_hash,
            object_schema_version="v2.0.1",
            chunk_version=self.index_version,
            model=self._model,
            dimensions=self._dimensions,
            normalization="cosine_float32",
            status="ready",
            expected_count=len(chunks),
            actual_count=actual,
            resume_cursor=actual,
            error=None,
            activated_at=datetime.now(UTC),
        )
        await self._manifests.mark_other_versions_stale(book_id, "embedding", version)
        return actual

    async def search(self, *, book_id: str, prepared_query: str, top_k: int = 12) -> list[SemanticChunkHit]:
        results = await self.search_many(
            book_id=book_id,
            prepared_queries=[prepared_query],
            top_k=top_k,
        )
        return results[0]

    async def search_many(
        self,
        *,
        book_id: str,
        prepared_queries: list[str],
        top_k: int = 12,
    ) -> list[list[SemanticChunkHit]]:
        return (
            await self.search_many_with_stats(
                book_id=book_id,
                prepared_queries=prepared_queries,
                top_k=top_k,
            )
        ).hits

    async def search_many_with_stats(
        self,
        *,
        book_id: str,
        prepared_queries: list[str],
        top_k: int = 12,
    ) -> SemanticSearchBatch:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not prepared_queries:
            return SemanticSearchBatch(hits=[], stats=_empty_search_stats())
        version = self.index_version
        if self._manifests is not None:
            active = await self._manifests.active(book_id, "embedding")
            if active is None:
                return SemanticSearchBatch(
                    hits=[[] for _ in prepared_queries],
                    stats=_empty_search_stats(query_count=len(prepared_queries)),
                )
            version = active.version
        cache_key = (book_id, version)
        repository_started = time.perf_counter()
        cached_matrix = self._matrix_cache.get(cache_key)
        matrix_cache_hit = cached_matrix is not None
        repository_ms = 0.0
        matrix_build_ms = 0.0
        if cached_matrix is None:
            records = await self._repository.list_raw_for_book(book_id=book_id, index_version=version)
            repository_ms = (time.perf_counter() - repository_started) * 1000.0
            matrix_started = time.perf_counter()
            matrix = (
                np.stack([np.frombuffer(record.vector, dtype="<f4", count=self._dimensions) for record in records])
                if records
                else np.empty((0, self._dimensions), dtype=np.float32)
            )
            matrix_norms = np.linalg.norm(matrix, axis=1)
            matrix_build_ms = (time.perf_counter() - matrix_started) * 1000.0
            self._matrix_cache[cache_key] = (records, matrix, matrix_norms)
            self._matrix_cache.move_to_end(cache_key)
            while len(self._matrix_cache) > 2:
                self._matrix_cache.popitem(last=False)
        else:
            records, matrix, matrix_norms = cached_matrix
            self._matrix_cache.move_to_end(cache_key)
        if not records:
            return SemanticSearchBatch(
                hits=[[] for _ in prepared_queries],
                stats=SemanticSearchStats(
                    query_count=len(prepared_queries),
                    query_cache_hits=0,
                    query_cache_misses=len(prepared_queries),
                    matrix_cache_hit=matrix_cache_hit,
                    repository_ms=repository_ms,
                    remote_embedding_ms=0.0,
                    matrix_build_ms=matrix_build_ms,
                    scoring_ms=0.0,
                ),
            )
        if any(record.dimensions != self._dimensions for record in records):
            raise ValueError("stored embedding dimension mismatch")

        hashes = [_query_embedding_hash(self._model, self._dimensions, value) for value in prepared_queries]
        cached_vectors = await self._repository.get_query_embeddings(
            model=self._model,
            dimensions=self._dimensions,
            query_hashes=list(dict.fromkeys(hashes)),
        )
        missing_by_hash: dict[str, str] = {}
        for query_hash, prepared_query in zip(hashes, prepared_queries, strict=True):
            if query_hash not in cached_vectors:
                missing_by_hash.setdefault(query_hash, prepared_query)
        remote_started = time.perf_counter()
        new_records: list[CachedQueryEmbedding] = []
        missing_items = list(missing_by_hash.items())
        for start in range(0, len(missing_items), self._batch_size):
            batch_items = missing_items[start : start + self._batch_size]
            batch = [value for _, value in batch_items]
            result = await self._provider.embed(batch)
            if len(result.vectors) != len(batch) or result.dimensions != self._dimensions:
                raise ValueError("embedding provider returned invalid query vectors")
            for (query_hash, _), vector in zip(batch_items, result.vectors, strict=True):
                cached_vectors[query_hash] = vector
                new_records.append(CachedQueryEmbedding(query_hash=query_hash, vector=vector))
        remote_embedding_ms = (time.perf_counter() - remote_started) * 1000.0 if missing_items else 0.0
        await self._repository.put_query_embeddings(
            model=self._model,
            dimensions=self._dimensions,
            records=new_records,
        )
        query_vectors = [cached_vectors[query_hash] for query_hash in hashes]

        scoring_started = time.perf_counter()
        queries = np.asarray(query_vectors, dtype=np.float32)
        query_norms = np.linalg.norm(queries, axis=1)
        denominators = np.outer(query_norms, matrix_norms)
        scores = np.divide(
            queries @ matrix.T,
            denominators,
            out=np.zeros((len(queries), len(records)), dtype=np.float32),
            where=denominators != 0,
        )
        limit = min(top_k, len(records))
        output: list[list[SemanticChunkHit]] = []
        for row in scores:
            # Full stable sorting preserves the existing score-desc/id-asc contract.
            order = sorted(range(len(records)), key=lambda index: (-float(row[index]), records[index].chunk.id))
            output.append(
                [SemanticChunkHit(chunk=records[index].chunk, score=float(row[index])) for index in order[:limit]]
            )
        scoring_ms = (time.perf_counter() - scoring_started) * 1000.0
        return SemanticSearchBatch(
            hits=output,
            stats=SemanticSearchStats(
                query_count=len(prepared_queries),
                query_cache_hits=sum(
                    query_hash in cached_vectors and query_hash not in missing_by_hash for query_hash in hashes
                ),
                query_cache_misses=sum(query_hash in missing_by_hash for query_hash in hashes),
                matrix_cache_hit=matrix_cache_hit,
                repository_ms=repository_ms,
                remote_embedding_ms=remote_embedding_ms,
                matrix_build_ms=matrix_build_ms,
                scoring_ms=scoring_ms,
            ),
        )

    async def is_indexed(self, book_id: str) -> bool:
        version = self.index_version
        if self._manifests is not None:
            active = await self._manifests.active(book_id, "embedding")
            if active is None:
                return False
            version = active.version
        return await self._repository.count(book_id=book_id, index_version=version) > 0


def _book_content_hash(blocks: list[DocumentBlock]) -> str:
    digest = sha256()
    for block in sorted(blocks, key=lambda value: value.order_index):
        digest.update(block.id.encode())
        digest.update(b"\0")
        digest.update(block.text.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def _query_embedding_hash(model: str, dimensions: int, prepared_query: str) -> str:
    material = f"{model}\0{dimensions}\0{prepared_query}".encode()
    return sha256(material).hexdigest()


def _empty_search_stats(*, query_count: int = 0) -> SemanticSearchStats:
    return SemanticSearchStats(
        query_count=query_count,
        query_cache_hits=0,
        query_cache_misses=0,
        matrix_cache_hit=False,
        repository_ms=0.0,
        remote_embedding_ms=0.0,
        matrix_build_ms=0.0,
        scoring_ms=0.0,
    )
