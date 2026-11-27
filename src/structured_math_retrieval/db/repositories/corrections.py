"""人工修正 repository。"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select

from structured_math_retrieval.db.repositories.base import Repository
from structured_math_retrieval.db.schema import StructureCorrection


class StructureCorrectionRepository(Repository):
    async def create(
        self,
        *,
        book_id: str,
        correction_type: str,
        payload: dict[str, Any],
    ) -> StructureCorrection:
        record = StructureCorrection(
            book_id=book_id,
            correction_type=correction_type,
            payload=payload,
        )
        async with self._session() as session:
            session.add(record)
            await session.commit()
            await session.refresh(record)
            return record

    async def list_by_book(self, book_id: str) -> list[StructureCorrection]:
        query = (
            select(StructureCorrection)
            .where(StructureCorrection.book_id == book_id)
            .order_by(StructureCorrection.created_at.asc())
        )
        async with self._session() as session:
            result = await session.execute(query)
            return list(result.scalars().all())
