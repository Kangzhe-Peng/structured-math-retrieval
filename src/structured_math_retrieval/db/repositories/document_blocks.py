"""教材块 repository（替换式写入 + 定位查询）。

对外统一使用 models.document.DocumentBlock（pydantic），内部转换为 ORM 行。
"""

from __future__ import annotations

from sqlalchemy import delete, func, select

from structured_math_retrieval.db.repositories.base import Repository
from structured_math_retrieval.db.schema import DocumentBlock as OrmBlock
from structured_math_retrieval.models.document import BlockType, DocumentBlock

_BLOCK_FIELDS = (
    "id",
    "book_id",
    "page_start",
    "page_end",
    "order_index",
    "block_type",
    "label",
    "heading_path",
    "text",
    "raw_text",
    "bbox",
    "source_json",
)


def _to_orm(block: DocumentBlock) -> OrmBlock:
    return OrmBlock(
        id=block.id,
        book_id=block.book_id,
        page_start=block.page_start,
        page_end=block.page_end,
        order_index=block.order_index,
        block_type=block.block_type.value,
        label=block.label,
        heading_path=block.heading_path,
        text=block.text,
        raw_text=block.raw_text,
        bbox=block.bbox,
        source_json=block.source_json,
    )


def _to_model(row: OrmBlock) -> DocumentBlock:
    return DocumentBlock(
        id=row.id,
        book_id=row.book_id,
        page_start=row.page_start,
        page_end=row.page_end,
        order_index=row.order_index,
        block_type=BlockType(row.block_type),
        label=row.label,
        heading_path=list(row.heading_path or []),
        text=row.text,
        raw_text=row.raw_text,
        bbox=row.bbox,
        source_json=row.source_json,
    )


class DocumentBlockRepository(Repository):
    async def replace_for_book(self, book_id: str, blocks: list[DocumentBlock]) -> int:
        async with self._session() as session:
            await session.execute(delete(OrmBlock).where(OrmBlock.book_id == book_id))
            for block in blocks:
                session.add(_to_orm(block))
            await session.commit()
            return len(blocks)

    async def get(self, block_id: str) -> DocumentBlock | None:
        async with self._session() as session:
            row = await session.get(OrmBlock, block_id)
            return _to_model(row) if row is not None else None

    async def get_many(self, block_ids: list[str]) -> list[DocumentBlock]:
        if not block_ids:
            return []
        query = select(OrmBlock).where(OrmBlock.id.in_(block_ids))
        async with self._session() as session:
            result = await session.execute(query)
            by_id = {row.id: _to_model(row) for row in result.scalars().all()}
            return [by_id[block_id] for block_id in block_ids if block_id in by_id]

    async def get_window(
        self, book_id: str, order_index: int, *, before: int = 1, after: int = 1
    ) -> list[DocumentBlock]:
        query = (
            select(OrmBlock)
            .where(
                OrmBlock.book_id == book_id,
                OrmBlock.order_index >= order_index - before,
                OrmBlock.order_index <= order_index + after,
            )
            .order_by(OrmBlock.order_index.asc())
        )
        async with self._session() as session:
            result = await session.execute(query)
            return [_to_model(row) for row in result.scalars().all()]

    async def list_for_book(self, book_id: str, *, limit: int = 100000) -> list[DocumentBlock]:
        query = select(OrmBlock).where(OrmBlock.book_id == book_id).order_by(OrmBlock.order_index.asc()).limit(limit)
        async with self._session() as session:
            result = await session.execute(query)
            return [_to_model(row) for row in result.scalars().all()]

    async def list_by_page(self, book_id: str, page: int) -> list[DocumentBlock]:
        query = (
            select(OrmBlock)
            .where(
                OrmBlock.book_id == book_id,
                OrmBlock.page_start <= page,
                OrmBlock.page_end >= page,
            )
            .order_by(OrmBlock.order_index.asc())
        )
        async with self._session() as session:
            result = await session.execute(query)
            return [_to_model(row) for row in result.scalars().all()]

    async def list_by_label(self, book_id: str, label: str) -> list[DocumentBlock]:
        query = (
            select(OrmBlock)
            .where(OrmBlock.book_id == book_id, OrmBlock.label.ilike(f"%{label}%"))
            .order_by(OrmBlock.order_index.asc())
        )
        async with self._session() as session:
            result = await session.execute(query)
            return [_to_model(row) for row in result.scalars().all()]

    async def list_by_types(
        self,
        book_id: str,
        block_types: list[str],
        *,
        limit: int = 30,
        around_order: int | None = None,
    ) -> list[DocumentBlock]:
        if not block_types or limit < 1:
            return []
        query = select(OrmBlock).where(
            OrmBlock.book_id == book_id,
            OrmBlock.block_type.in_(block_types),
        )
        if around_order is None:
            query = query.order_by(OrmBlock.order_index.asc())
        else:
            query = query.order_by(func.abs(OrmBlock.order_index - around_order), OrmBlock.order_index.asc())
        async with self._session() as session:
            result = await session.execute(query.limit(limit))
            return [_to_model(row) for row in result.scalars().all()]

    async def count_for_book(self, book_id: str) -> int:
        query = select(func.count()).select_from(OrmBlock).where(OrmBlock.book_id == book_id)
        async with self._session() as session:
            result = await session.execute(query)
            return int(result.scalar_one())

    async def list_for_section(
        self,
        book_id: str,
        *,
        title: str,
        start_page: int,
        end_page: int,
    ) -> list[DocumentBlock]:
        blocks: list[DocumentBlock] = []
        for page in range(start_page, end_page + 1):
            blocks.extend(await self.list_by_page(book_id, page))
        deduped = {block.id: block for block in blocks}
        normalized_title = "".join(title.lower().split())
        anchored = [
            block
            for block in deduped.values()
            if any(normalized_title in "".join(heading.lower().split()) for heading in block.heading_path)
            or (block.block_type.value == "heading" and normalized_title in "".join(block.text.lower().split()))
        ]
        return sorted(anchored or list(deduped.values()), key=lambda block: block.order_index)
