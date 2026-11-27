"""Repositories for evidence-backed textbook terms and extraction runs."""

from __future__ import annotations

from typing import Any

from sqlalchemy import delete, select

from structured_math_retrieval.db.repositories.base import Repository
from structured_math_retrieval.db.schema import MathTerm, MathTermExtractionRun


def normalize_term(value: str) -> str:
    return "".join(char.lower() for char in value.strip() if char.isalnum() or "\u3400" <= char <= "\u9fff")


class MathTermRepository(Repository):
    async def list_for_book(self, book_id: str) -> list[MathTerm]:
        query = select(MathTerm).where(MathTerm.book_id == book_id).order_by(MathTerm.canonical_term)
        async with self._session() as session:
            result = await session.execute(query)
            return list(result.scalars().all())

    async def match(self, book_id: str, query_text: str) -> list[MathTerm]:
        normalized_query = normalize_term(query_text)
        rows = await self.list_for_book(book_id)
        candidates: list[tuple[MathTerm, str]] = []
        for row in rows:
            values = [row.canonical_term, *(row.aliases or [])]
            match = max(
                (normalize_term(value) for value in values if normalize_term(value) in normalized_query),
                key=len,
                default="",
            )
            if match:
                candidates.append((row, match))
        selected: list[tuple[MathTerm, str]] = []
        for row, match in sorted(candidates, key=lambda item: len(item[1]), reverse=True):
            if any(match in selected_match for _, selected_match in selected):
                continue
            selected.append((row, match))
        return [row for row, _ in selected]

    async def replace_for_book(self, book_id: str, terms: list[dict[str, Any]]) -> int:
        merged: dict[str, dict[str, Any]] = {}
        for term in terms:
            normalized = normalize_term(str(term["canonical_term"]))
            if len(normalized) < 2:
                continue
            current = merged.get(normalized)
            if current is None:
                merged[normalized] = {**term, "normalized_term": normalized}
                continue
            current["aliases"] = sorted(set(current.get("aliases", [])) | set(term.get("aliases", [])))
            current["section_ids"] = sorted(set(current.get("section_ids", [])) | set(term.get("section_ids", [])))
            current["evidence_block_ids"] = sorted(
                set(current.get("evidence_block_ids", [])) | set(term.get("evidence_block_ids", []))
            )
            current["confidence"] = max(float(current.get("confidence", 0)), float(term.get("confidence", 0)))
            if term.get("source") == "model":
                current["source"] = "model"

        async with self._session() as session:
            await session.execute(delete(MathTerm).where(MathTerm.book_id == book_id))
            for term in merged.values():
                session.add(MathTerm(book_id=book_id, **term))
            await session.commit()
        return len(merged)

    async def link_objects(self, book_id: str, object_ids_by_block: dict[str, list[str]]) -> int:
        updated = 0
        async with self._session() as session:
            result = await session.execute(select(MathTerm).where(MathTerm.book_id == book_id))
            for term in result.scalars().all():
                object_ids: list[str] = []
                for block_id in [term.definition_block_id, *(term.evidence_block_ids or [])]:
                    if block_id:
                        object_ids.extend(object_ids_by_block.get(block_id, []))
                linked = list(dict.fromkeys(object_ids))
                if linked != list(term.object_ids or []):
                    term.object_ids = linked
                    updated += 1
            await session.commit()
        return updated


class MathTermExtractionRunRepository(Repository):
    async def get_success(
        self, *, book_id: str, section_id: str, input_hash: str, schema_version: str
    ) -> MathTermExtractionRun | None:
        query = select(MathTermExtractionRun).where(
            MathTermExtractionRun.book_id == book_id,
            MathTermExtractionRun.section_id == section_id,
            MathTermExtractionRun.input_hash == input_hash,
            MathTermExtractionRun.schema_version == schema_version,
            MathTermExtractionRun.status == "completed",
        )
        async with self._session() as session:
            result = await session.execute(query.order_by(MathTermExtractionRun.updated_at.desc()).limit(1))
            return result.scalar_one_or_none()

    async def record(
        self,
        *,
        book_id: str,
        section_id: str,
        input_hash: str,
        model: str,
        thinking: str,
        schema_version: str,
        status: str,
        result_json: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> MathTermExtractionRun:
        query = select(MathTermExtractionRun).where(
            MathTermExtractionRun.book_id == book_id,
            MathTermExtractionRun.section_id == section_id,
            MathTermExtractionRun.input_hash == input_hash,
            MathTermExtractionRun.model == model,
            MathTermExtractionRun.schema_version == schema_version,
        )
        async with self._session() as session:
            result = await session.execute(query.limit(1))
            row = result.scalar_one_or_none()
            if row is None:
                row = MathTermExtractionRun(
                    book_id=book_id,
                    section_id=section_id,
                    input_hash=input_hash,
                    model=model,
                    thinking=thinking,
                    schema_version=schema_version,
                    status=status,
                )
                session.add(row)
            row.status = status
            row.result_json = result_json or {}
            row.error = error
            await session.commit()
            await session.refresh(row)
            return row

    async def clear_for_book(self, book_id: str) -> None:
        async with self._session() as session:
            await session.execute(delete(MathTermExtractionRun).where(MathTermExtractionRun.book_id == book_id))
            await session.commit()
