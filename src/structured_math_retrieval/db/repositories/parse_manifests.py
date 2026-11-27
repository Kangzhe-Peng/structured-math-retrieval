"""Versioned textbook parse-manifest persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from structured_math_retrieval.db.repositories.base import Repository
from structured_math_retrieval.db.schema import Book, TextbookParseManifest


class ParseManifestRepository(Repository):
    async def activate_ready(
        self,
        *,
        book_id: str,
        book_sha256: str,
        parser_name: str,
        parser_version: str,
        config_hash: str,
        config_json: dict[str, Any],
        artifact_hash: str | None,
        artifact_dir: str | None,
        page_count: int | None,
        block_count: int,
        formula_count: int,
        quality_json: dict[str, Any],
    ) -> TextbookParseManifest:
        now = datetime.now(UTC)
        row = TextbookParseManifest(
            book_id=book_id,
            book_sha256=book_sha256,
            parser_name=parser_name,
            parser_version=parser_version,
            config_hash=config_hash,
            config_json=config_json,
            artifact_hash=artifact_hash,
            artifact_dir=artifact_dir,
            status="ready",
            page_count=page_count,
            block_count=block_count,
            formula_count=formula_count,
            quality_json=quality_json,
            activated_at=now,
        )
        async with self._session() as session:
            existing = (
                await session.execute(
                    select(TextbookParseManifest).where(
                        TextbookParseManifest.book_id == book_id,
                        TextbookParseManifest.parser_name == parser_name,
                        TextbookParseManifest.parser_version == parser_version,
                        TextbookParseManifest.config_hash == config_hash,
                        TextbookParseManifest.artifact_hash == artifact_hash,
                    )
                )
            ).scalar_one_or_none()
            if existing is not None:
                row = existing
                row.status = "ready"
                row.page_count = page_count
                row.block_count = block_count
                row.formula_count = formula_count
                row.quality_json = quality_json
                row.error = None
                row.activated_at = now
            else:
                session.add(row)
                await session.flush()
            book = await session.get(Book, book_id)
            if book is not None:
                book.active_parse_manifest_id = row.id
                book.parsed_dir_path = artifact_dir
            await session.commit()
            await session.refresh(row)
            return row

    async def list_for_book(self, book_id: str) -> list[TextbookParseManifest]:
        query = (
            select(TextbookParseManifest)
            .where(TextbookParseManifest.book_id == book_id)
            .order_by(TextbookParseManifest.created_at.desc())
        )
        async with self._session() as session:
            return list((await session.execute(query)).scalars().all())

    async def active(self, book_id: str) -> TextbookParseManifest | None:
        async with self._session() as session:
            book = await session.get(Book, book_id)
            if book is None or not book.active_parse_manifest_id:
                return None
            return await session.get(TextbookParseManifest, book.active_parse_manifest_id)
