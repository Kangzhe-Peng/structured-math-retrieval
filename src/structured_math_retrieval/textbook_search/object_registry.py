"""Deterministic mathematical-object registry and term-quality assessment."""

from __future__ import annotations

import re
from hashlib import sha256
from typing import cast

from structured_math_retrieval.db.repositories.books import BookRepository
from structured_math_retrieval.db.repositories.math_terms import MathTermRepository, normalize_term
from structured_math_retrieval.db.repositories.textbook_v2 import (
    TermQualityReportRepository,
    TextbookObjectRepository,
)
from structured_math_retrieval.db.schema import Section, TextbookObject
from structured_math_retrieval.models.document import BlockType, DocumentBlock

_OBJECT_TYPES = {
    BlockType.DEFINITION,
    BlockType.THEOREM,
    BlockType.LEMMA,
    BlockType.PROPOSITION,
    BlockType.COROLLARY,
    BlockType.PROOF,
    BlockType.EXAMPLE,
    BlockType.EXERCISE,
    BlockType.REMARK,
}
_STATEMENT_TYPES = {
    BlockType.DEFINITION,
    BlockType.THEOREM,
    BlockType.LEMMA,
    BlockType.PROPOSITION,
    BlockType.COROLLARY,
}
_BODY_OBJECT_TYPES = _OBJECT_TYPES - _STATEMENT_TYPES
_ENUMERATED_CONTINUATION = re.compile(
    r"^\s*(?:[•·]\s*)?(?:\(\s*(?:[ivxlcdm]+|\d+|[a-z])\s*\)|"
    r"(?:[ivxlcdm]+|\d+|[a-z])[.)])\s*",
    re.IGNORECASE,
)
_NEW_TOPIC_START = re.compile(
    r"^\s*(?:设|定义|称|给定|令|let\b|define\b|we\s+(?:now|next)\b)",
    re.IGNORECASE,
)
_STATEMENT_CONTINUATION_CUE = re.compile(
    r"(?:则|如下|满足|有|成立|following|satisf(?:y|ies)|then|:|：)\s*[.。]?\s*$",
    re.IGNORECASE,
)
_MAX_CONTINUATION_BLOCKS = 64
_MAX_CONTINUATION_PAGE_SPAN = 4


class TextbookObjectRegistryService:
    def __init__(
        self,
        *,
        objects: TextbookObjectRepository,
        terms: MathTermRepository,
        quality_reports: TermQualityReportRepository,
        books: BookRepository,
        parser_version: str,
    ) -> None:
        self._objects = objects
        self._terms = terms
        self._quality_reports = quality_reports
        self._books = books
        self._parser_version = parser_version

    async def rebuild(
        self, *, book_id: str, blocks: list[DocumentBlock], sections: list[Section]
    ) -> tuple[list[TextbookObject], str]:
        await self._books.update_retrieval_quality(
            book_id,
            object_registry_status="building",
            object_schema_version=self._parser_version,
        )
        specs = _deduplicate_specs(_build_specs(blocks, sections, parser_version=self._parser_version))
        objects = await self._objects.sync(book_id, specs)
        object_ids_by_block = await self._objects.object_ids_by_block(book_id)
        await self._terms.link_objects(book_id, object_ids_by_block)
        quality = await self._assess_quality(book_id, blocks, sections, objects)
        await self._books.update_retrieval_quality(
            book_id,
            term_quality_status=quality,
            object_registry_status="ready",
            object_schema_version=self._parser_version,
        )
        return objects, quality

    async def _assess_quality(
        self,
        book_id: str,
        blocks: list[DocumentBlock],
        sections: list[Section],
        objects: list[TextbookObject],
    ) -> str:
        block_by_id = {block.id: block for block in blocks}
        explicit = [block for block in blocks if block.block_type in _OBJECT_TYPES and block.label]
        matched_blocks = {block_id for obj in objects for block_id in obj.source_block_ids}
        explicit_matched = sum(block.id in matched_blocks for block in explicit)
        evidence_ids = [block_id for obj in objects for block_id in obj.source_block_ids]
        evidence_valid = sum(block_id in block_by_id for block_id in evidence_ids)

        terms = await self._terms.list_for_book(book_id)
        sampled_aliases: list[tuple[str, list[str]]] = []
        for term in terms:
            evidence_text = [block_by_id[value].text for value in term.evidence_block_ids if value in block_by_id]
            for alias in term.aliases:
                sampled_aliases.append((alias, evidence_text))
                if len(sampled_aliases) >= 100:
                    break
            if len(sampled_aliases) >= 100:
                break
        alias_valid = sum(
            any(normalize_term(alias) in normalize_term(text) for text in evidence_text)
            for alias, evidence_text in sampled_aliases
        )
        explicit_rate = explicit_matched / len(explicit) if explicit else 1.0
        evidence_rate = evidence_valid / len(evidence_ids) if evidence_ids else 1.0
        alias_rate = alias_valid / len(sampled_aliases) if sampled_aliases else 1.0
        object_sections = {obj.section_id for obj in objects if obj.section_id}
        empty_sections = [section.id for section in sections if section.id not in object_sections]
        if evidence_rate < 1.0 or explicit_rate < 0.9 or alias_rate < 0.85:
            status = "fail"
        elif explicit_rate >= 0.98 and evidence_rate == 1.0 and alias_rate >= 0.95:
            status = "pass"
        else:
            status = "warn"
        await self._quality_reports.create(
            book_id=book_id,
            schema_version=self._parser_version,
            status=status,
            explicit_objects_total=len(explicit),
            explicit_objects_matched=explicit_matched,
            evidence_total=len(evidence_ids),
            evidence_valid=evidence_valid,
            aliases_sampled=len(sampled_aliases),
            aliases_valid=alias_valid,
            empty_section_ids=empty_sections,
            metrics_json={
                "explicit_object_coverage": explicit_rate,
                "evidence_validity": evidence_rate,
                "sampled_alias_validity": alias_rate,
                "active_objects": len(objects),
            },
        )
        return status


def _deduplicate_specs(specs: list[dict[str, object]]) -> list[dict[str, object]]:
    """Coalesce exact duplicate object specs before hitting the database constraint.

    OCR/layout parsers can legitimately emit the same labelled statement twice, for
    example when a running header or a repeated proof fragment is present. The
    registry identity contract already treats ``alignment_key`` plus ``content_hash``
    as one object, so retaining the first occurrence is deterministic and matches
    the persistent uniqueness constraint.
    """

    unique: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for spec in specs:
        identity = (str(spec["alignment_key"]), str(spec["content_hash"]))
        if identity in seen:
            continue
        seen.add(identity)
        unique.append(spec)
    return unique


def _build_specs(
    blocks: list[DocumentBlock], sections: list[Section], *, parser_version: str
) -> list[dict[str, object]]:
    ordered = sorted(blocks, key=lambda value: value.order_index)
    specs: list[dict[str, object]] = []
    statement_index: int | None = None
    statement_heading: tuple[str, ...] = ()
    open_index: int | None = None
    open_heading: tuple[str, ...] = ()
    open_type: BlockType | None = None
    open_start_page = 0
    continuation_count = 0
    enumerated_count = 0
    proof_parent_index: int | None = None
    for block in ordered:
        if open_index is not None and block.block_type not in _OBJECT_TYPES:
            candidate = specs[open_index]
            if _is_object_continuation(
                block,
                object_type=open_type,
                heading=open_heading,
                start_page=open_start_page,
                initial_text=str(candidate["display_name"]),
                continuation_count=continuation_count,
                enumerated_count=enumerated_count,
            ):
                _append_continuation(candidate, block, object_type=open_type)
                if open_type is BlockType.PROOF and proof_parent_index is not None:
                    parent = specs[proof_parent_index]
                    _append_unique(parent, "proof_block_ids", block.id)
                    _append_unique(parent, "source_block_ids", block.id)
                continuation_count += 1
                if _is_enumerated(block.text):
                    enumerated_count += 1
                continue
            open_index = None
            open_type = None
            proof_parent_index = None
        if block.block_type not in _OBJECT_TYPES:
            if block.block_type is BlockType.HEADING:
                statement_index = None
            continue
        source_ids = [block.id]
        statement_ids = [block.id] if block.block_type in _STATEMENT_TYPES else []
        proof_ids = [block.id] if block.block_type is BlockType.PROOF else []
        body_ids = [block.id]
        parent_label: str | None = None
        if block.block_type is BlockType.PROOF and statement_index is not None:
            candidate = specs[statement_index]
            if tuple(block.heading_path) == statement_heading:
                prior = list(cast(list[str], candidate["proof_block_ids"]))
                candidate["proof_block_ids"] = [*prior, block.id]
                source_blocks = list(cast(list[str], candidate["source_block_ids"]))
                candidate["source_block_ids"] = [*source_blocks, block.id]
                parent_label = str(candidate.get("canonical_label") or candidate["alignment_key"])

        content_hash = sha256(block.text.strip().encode("utf-8")).hexdigest()
        label = block.label.strip() if block.label else None
        if block.block_type is BlockType.PROOF and parent_label:
            alignment_key = f"proof:{_compact(parent_label)}"
        elif label:
            alignment_key = f"{block.block_type.value}:{_compact(label)}:{_compact_heading(block.heading_path)}"
        else:
            alignment_key = f"{block.block_type.value}:{_compact_heading(block.heading_path)}:{content_hash[:20]}"
        display_name = _display_name(block, label)
        specs.append(
            {
                "section_id": _section_for(block, sections),
                "alignment_key": alignment_key,
                "source_block_ids": source_ids,
                "object_type": block.block_type.value,
                "canonical_label": label,
                "display_name": display_name,
                "heading_path": list(block.heading_path),
                "page_start": block.page_start,
                "page_end": block.page_end,
                "statement_block_ids": statement_ids,
                "proof_block_ids": proof_ids,
                "body_block_ids": body_ids,
                "content_hash": content_hash,
                "structure_version": "v2-contiguous-body",
                "parser_version": parser_version,
                "confidence": 1.0 if label or block.block_type is BlockType.PROOF else 0.85,
                "status": "active",
                "superseded_by": None,
            }
        )
        open_index = len(specs) - 1
        open_heading = tuple(block.heading_path)
        open_type = block.block_type
        open_start_page = block.page_start
        continuation_count = 0
        enumerated_count = 0
        proof_parent_index = statement_index if block.block_type is BlockType.PROOF else None
        if block.block_type in _STATEMENT_TYPES:
            statement_index = open_index
            statement_heading = open_heading
        elif block.block_type is not BlockType.PROOF:
            statement_index = None
    return specs


def _is_object_continuation(
    block: DocumentBlock,
    *,
    object_type: BlockType | None,
    heading: tuple[str, ...],
    start_page: int,
    initial_text: str,
    continuation_count: int,
    enumerated_count: int,
) -> bool:
    if object_type is None or tuple(block.heading_path) != heading:
        return False
    if continuation_count >= _MAX_CONTINUATION_BLOCKS:
        return False
    if block.page_end - start_page > _MAX_CONTINUATION_PAGE_SPAN:
        return False
    if block.block_type not in {
        BlockType.PARAGRAPH,
        BlockType.FORMULA,
        BlockType.FIGURE,
        BlockType.UNKNOWN,
    }:
        return False
    if object_type in _STATEMENT_TYPES:
        if block.block_type is BlockType.FORMULA:
            return True
        if block.block_type not in {BlockType.PARAGRAPH, BlockType.UNKNOWN}:
            return False
        if _is_enumerated(block.text):
            return True
        return continuation_count == 0 and bool(_STATEMENT_CONTINUATION_CUE.search(initial_text))
    if object_type in _BODY_OBJECT_TYPES:
        return not (
            block.block_type in {BlockType.PARAGRAPH, BlockType.UNKNOWN}
            and continuation_count >= 3
            and (enumerated_count > 0 or continuation_count >= 6)
            and _NEW_TOPIC_START.match(block.text)
        )
    return False


def _append_continuation(candidate: dict[str, object], block: DocumentBlock, *, object_type: BlockType | None) -> None:
    _append_unique(candidate, "source_block_ids", block.id)
    _append_unique(candidate, "body_block_ids", block.id)
    if object_type in _STATEMENT_TYPES:
        _append_unique(candidate, "statement_block_ids", block.id)
    elif object_type is BlockType.PROOF:
        _append_unique(candidate, "proof_block_ids", block.id)
    candidate["page_end"] = max(cast(int, candidate["page_end"]), block.page_end)


def _append_unique(candidate: dict[str, object], field: str, block_id: str) -> None:
    values = list(cast(list[str], candidate[field]))
    if block_id not in values:
        candidate[field] = [*values, block_id]


def _is_enumerated(text: str) -> bool:
    return bool(_ENUMERATED_CONTINUATION.match(text))


def _section_for(block: DocumentBlock, sections: list[Section]) -> str | None:
    containing = [
        section
        for section in sections
        if section.start_page is not None
        and (section.end_page or section.start_page) >= block.page_start
        and section.start_page <= block.page_end
    ]
    if not containing:
        return None
    matching = [
        section
        for section in containing
        if any(_compact(section.title) in _compact(heading) for heading in block.heading_path)
    ]
    pool = matching or containing
    return min(pool, key=lambda value: (value.end_page or value.start_page or 0) - (value.start_page or 0)).id


def _display_name(block: DocumentBlock, label: str | None) -> str:
    first = " ".join(block.text.strip().splitlines()[:2])
    if label:
        first = re.sub(rf"^{re.escape(label)}[.：:\s-]*", "", first, flags=re.IGNORECASE).strip()
    return (first or label or block.block_type.value)[:512]


def _compact(value: str) -> str:
    return "".join(char.lower() for char in value if char.isalnum() or "\u3400" <= char <= "\u9fff")


def _compact_heading(values: list[str]) -> str:
    return "/".join(_compact(value) for value in values[-3:])
