"""章节/小节 repository。"""

from __future__ import annotations

from sqlalchemy import select

from structured_math_retrieval.db.repositories.base import Repository
from structured_math_retrieval.db.schema import Chapter, Section
from structured_math_retrieval.ingestion.structure import ChapterSpec, SectionSpec


class ChapterRepository(Repository):
    async def replace_for_book(self, book_id: str, chapters: list[ChapterSpec]) -> None:
        async with self._session() as session:
            existing = await session.execute(select(Chapter).where(Chapter.book_id == book_id))
            for row in existing.scalars().all():
                await session.delete(row)
            for spec in chapters:
                session.add(
                    Chapter(
                        id=spec.chapter_id,
                        book_id=book_id,
                        index=spec.index,
                        title=spec.title,
                        start_page=spec.start_page,
                        end_page=spec.end_page,
                    )
                )
            await session.commit()

    async def list_by_book(self, book_id: str) -> list[Chapter]:
        query = select(Chapter).where(Chapter.book_id == book_id).order_by(Chapter.index.asc())
        async with self._session() as session:
            result = await session.execute(query)
            return list(result.scalars().all())


class SectionRepository(Repository):
    async def replace_for_book(self, book_id: str, sections: list[SectionSpec]) -> None:
        async with self._session() as session:
            chapter_ids = [s.chapter_id for s in sections]
            if chapter_ids:
                existing = await session.execute(select(Section).where(Section.chapter_id.in_(chapter_ids)))
                for row in existing.scalars().all():
                    await session.delete(row)
            for spec in sections:
                session.add(
                    Section(
                        id=spec.section_id,
                        chapter_id=spec.chapter_id,
                        index=spec.index,
                        title=spec.title,
                        start_page=spec.start_page,
                        end_page=spec.end_page,
                    )
                )
            await session.commit()

    async def list_by_chapter(self, chapter_id: str) -> list[Section]:
        query = select(Section).where(Section.chapter_id == chapter_id).order_by(Section.index.asc())
        async with self._session() as session:
            result = await session.execute(query)
            return list(result.scalars().all())

    async def get(self, section_id: str) -> Section | None:
        async with self._session() as session:
            return await session.get(Section, section_id)

    async def list_by_book(self, book_id: str) -> list[Section]:
        query = (
            select(Section)
            .join(Chapter, Section.chapter_id == Chapter.id)
            .where(Chapter.book_id == book_id)
            .order_by(Chapter.index.asc(), Section.index.asc())
        )
        async with self._session() as session:
            result = await session.execute(query)
            return list(result.scalars().all())
