"""教材 repository（Phase 1 将扩展导入相关方法）。"""

from __future__ import annotations

from sqlalchemy import select

from structured_math_retrieval.db.repositories.base import Repository
from structured_math_retrieval.db.schema import Book


class BookRepository(Repository):
    async def create(
        self,
        *,
        title: str,
        sha256: str,
        original_pdf_path: str,
        parsed_dir_path: str | None = None,
        status: str = "importing",
    ) -> Book:
        book = Book(
            title=title,
            sha256=sha256,
            original_pdf_path=original_pdf_path,
            parsed_dir_path=parsed_dir_path,
            status=status,
        )
        async with self._session() as session:
            session.add(book)
            await session.commit()
            await session.refresh(book)
            return book

    async def get(self, book_id: str) -> Book | None:
        async with self._session() as session:
            return await session.get(Book, book_id)

    async def get_by_sha256(self, sha256: str) -> Book | None:
        async with self._session() as session:
            result = await session.execute(select(Book).where(Book.sha256 == sha256).limit(1))
            return result.scalar_one_or_none()

    async def list(self) -> list[Book]:
        async with self._session() as session:
            result = await session.execute(select(Book).order_by(Book.created_at.desc()))
            return list(result.scalars().all())

    async def update_status(self, book_id: str, status: str) -> Book | None:
        async with self._session() as session:
            book = await session.get(Book, book_id)
            if book is None:
                return None
            book.status = status
            await session.commit()
            await session.refresh(book)
            return book

    async def update_language(
        self,
        book_id: str,
        *,
        language: str,
        confidence: float,
        han_count: int,
        latin_count: int,
        sample_version: str,
    ) -> Book | None:
        async with self._session() as session:
            book = await session.get(Book, book_id)
            if book is None:
                return None
            book.language = language
            book.language_confidence = confidence
            book.language_han_count = han_count
            book.language_latin_count = latin_count
            book.language_sample_version = sample_version
            await session.commit()
            await session.refresh(book)
            return book

    async def update_term_progress(
        self,
        book_id: str,
        *,
        status: str,
        total: int,
        completed: int,
        failed: int = 0,
        error: str | None = None,
    ) -> Book | None:
        async with self._session() as session:
            book = await session.get(Book, book_id)
            if book is None:
                return None
            book.term_index_status = status
            book.term_sections_total = total
            book.term_sections_completed = completed
            book.term_sections_failed = failed
            book.term_index_error = error
            await session.commit()
            await session.refresh(book)
            return book

    async def update_retrieval_quality(
        self,
        book_id: str,
        *,
        term_quality_status: str | None = None,
        object_registry_status: str | None = None,
        object_schema_version: str | None = None,
    ) -> Book | None:
        async with self._session() as session:
            book = await session.get(Book, book_id)
            if book is None:
                return None
            if term_quality_status is not None:
                book.term_quality_status = term_quality_status
            if object_registry_status is not None:
                book.object_registry_status = object_registry_status
            if object_schema_version is not None:
                book.object_schema_version = object_schema_version
            await session.commit()
            await session.refresh(book)
            return book
