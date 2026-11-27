"""FTS5 全文检索 repository。"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import text

from structured_math_retrieval.db.repositories.base import Repository
from structured_math_retrieval.models.document import DocumentBlock


@dataclass(frozen=True)
class SearchHit:
    block_id: str
    snippet: str
    score: float = 0.0


class FtsRepository(Repository):
    async def rebuild(self, book_id: str, blocks: list[DocumentBlock]) -> int:
        async with self._session() as session:
            await session.execute(
                text("DELETE FROM document_blocks_fts WHERE book_id = :book_id").bindparams(book_id=book_id)
            )
            for block in blocks:
                await session.execute(
                    text(
                        "INSERT INTO document_blocks_fts (book_id, block_id, text) VALUES (:book_id, :block_id, :text)"
                    ).bindparams(book_id=book_id, block_id=block.id, text=block.text)
                )
            await session.commit()
            return len(blocks)

    async def search(self, book_id: str, query: str, *, limit: int = 20) -> list[SearchHit]:
        match_expr = f'"{query.strip().replace(chr(34), "")}"'
        sql = text(
            "SELECT block_id, snippet(document_blocks_fts, 2, '[', ']', '…', 8) AS snip, "
            "bm25(document_blocks_fts) AS rank "
            "FROM document_blocks_fts "
            "WHERE document_blocks_fts MATCH :match_expr AND book_id = :book_id "
            "ORDER BY rank LIMIT :limit"
        )
        async with self._session() as session:
            result = await session.execute(sql.bindparams(match_expr=match_expr, book_id=book_id, limit=limit))
            return [SearchHit(block_id=row.block_id, snippet=row.snip, score=-float(row.rank)) for row in result]

    async def search_terms(self, book_id: str, terms: list[str], *, limit: int = 20) -> list[SearchHit]:
        clean = [term.strip().replace('"', "") for term in terms if term.strip()]
        if not clean:
            return []
        match_expr = " OR ".join(f'"{term}"' for term in clean[:12])
        sql = text(
            "SELECT block_id, snippet(document_blocks_fts, 2, '[', ']', '…', 8) AS snip, "
            "bm25(document_blocks_fts) AS rank FROM document_blocks_fts "
            "WHERE document_blocks_fts MATCH :match_expr AND book_id = :book_id "
            "ORDER BY rank LIMIT :limit"
        )
        async with self._session() as session:
            result = await session.execute(sql.bindparams(match_expr=match_expr, book_id=book_id, limit=limit))
            return [SearchHit(block_id=row.block_id, snippet=row.snip, score=-float(row.rank)) for row in result]
