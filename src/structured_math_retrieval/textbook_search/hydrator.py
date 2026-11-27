"""Object-aware selective hydration and narrow active-context composition."""

from __future__ import annotations

import re

from structured_math_retrieval.db.repositories.document_blocks import DocumentBlockRepository
from structured_math_retrieval.db.repositories.textbook_v2 import TextbookObjectRepository
from structured_math_retrieval.db.schema import TextbookObject
from structured_math_retrieval.models.document import DocumentBlock
from structured_math_retrieval.textbook_search.models import (
    ContextObject,
    ContextRepresentation,
    ObjectRole,
    SourceCandidate,
)


class SelectiveHydrator:
    def __init__(
        self,
        blocks: DocumentBlockRepository,
        *,
        objects: TextbookObjectRepository | None = None,
        per_object_chars: int = 4000,
    ) -> None:
        self._blocks = blocks
        self._objects = objects
        self._per_object_chars = per_object_chars

    async def hydrate(
        self,
        candidates: list[SourceCandidate],
        *,
        role: ObjectRole = ObjectRole.PRIMARY,
        force_compact: bool = False,
        why_needed: dict[str, str] | None = None,
    ) -> list[ContextObject]:
        object_rows = (
            {row.id: row for row in await self._objects.get_many([c.object_id for c in candidates if c.object_id])}
            if self._objects is not None
            else {}
        )
        requested_ids: list[str] = []
        for candidate in candidates:
            row = object_rows.get(candidate.object_id or "")
            requested_ids.extend(_representation_block_ids(row) if row is not None else [candidate.block_id or ""])
        blocks = {block.id: block for block in await self._blocks.get_many([value for value in requested_ids if value])}
        hydrated: list[ContextObject] = []
        for candidate in candidates:
            row = object_rows.get(candidate.object_id or "")
            selected_blocks = (
                [blocks[value] for value in _representation_block_ids(row) if value in blocks] if row else []
            )
            if not selected_blocks and candidate.block_id in blocks:
                selected_blocks = [blocks[candidate.block_id]]
            representation = _representation(row, role=role, force_compact=force_compact)
            text = _render_object_text(row, selected_blocks, representation, fallback=candidate.preview)
            if len(text) > self._per_object_chars:
                text = text[: self._per_object_chars].rstrip() + "\n[对象文本已按单对象上限截断]"
            primary_block = selected_blocks[0] if selected_blocks else None
            source_ids = (
                list(row.source_block_ids) if row is not None else [candidate.block_id] if candidate.block_id else []
            )
            hydrated.append(
                ContextObject(
                    source_id=candidate.source_id,
                    block_id=primary_block.id if primary_block else candidate.block_id,
                    object_id=row.id if row is not None else candidate.object_id,
                    source_block_ids=source_ids,
                    source_type=candidate.source_type,
                    object_type=row.object_type if row is not None else candidate.object_type,
                    label=(row.canonical_label if row is not None else None)
                    or (primary_block.label if primary_block else candidate.label),
                    page_start=(row.page_start if row is not None else None)
                    or (primary_block.page_start if primary_block else candidate.page_start),
                    heading_path=(list(row.heading_path) if row is not None else [])
                    or (primary_block.heading_path if primary_block else candidate.heading_path),
                    representation=representation,
                    role=role,
                    why_needed=(why_needed or {}).get(row.id if row is not None else candidate.source_id),
                    compact_strategy=_compact_strategy(row, representation),
                    text=text,
                )
            )
        return hydrated


def render_context(
    primary: list[ContextObject],
    dependencies: list[ContextObject] | None = None,
    supplemental: list[ContextObject] | None = None,
    *,
    max_chars: int = 12000,
) -> str:
    groups = [
        ("主教材对象", primary),
        ("必要依赖", dependencies or []),
        ("受控补充对象", supplemental or []),
    ]
    rendered: list[str] = []
    used = 0
    for group_name, objects in groups:
        for index, obj in enumerate(objects, 1):
            heading = " > ".join(obj.heading_path) or "未标注小节"
            header = (
                f"[{group_name} {index}; object_id={obj.object_id or '无'}; 类型={obj.object_type}; "
                f"标签={obj.label or '无'}; 表示={obj.representation.value}; 页码={obj.page_start or '未知'}; "
                f"来源={obj.source_type.value}; 小节={heading}]"
            )
            why = f"\n[需要原因] {obj.why_needed}" if obj.why_needed else ""
            chunk = f"{header}{why}\n{obj.text}"
            if used + len(chunk) > max_chars:
                return "\n\n".join(rendered)
            rendered.append(chunk)
            used += len(chunk)
    return "\n\n".join(rendered)


def _representation_block_ids(row: TextbookObject | None) -> list[str]:
    if row is None:
        return []
    if row.object_type in {"definition", "theorem", "lemma", "proposition", "corollary"}:
        return list(row.statement_block_ids or row.body_block_ids or row.source_block_ids)
    return list(row.body_block_ids or row.source_block_ids)


def _representation(row: TextbookObject | None, *, role: ObjectRole, force_compact: bool) -> ContextRepresentation:
    if force_compact or role is not ObjectRole.PRIMARY:
        return ContextRepresentation.COMPACT
    if row is not None and row.object_type in {"proof", "example", "exercise"}:
        return ContextRepresentation.COMPACT
    return ContextRepresentation.FULL


def _render_object_text(
    row: TextbookObject | None,
    blocks: list[DocumentBlock],
    representation: ContextRepresentation,
    *,
    fallback: str,
) -> str:
    text = "\n".join(block.text.strip() for block in blocks if block.text.strip()) or fallback
    if representation is ContextRepresentation.FULL or row is None:
        return text
    if row.object_type == "proof":
        return _proof_skeleton(text)
    if row.object_type in {"theorem", "lemma", "proposition", "corollary", "definition"}:
        return text
    if row.object_type in {"example", "exercise"}:
        return _example_compact(text)
    if len(text) <= 1800:
        return text
    return text[:1400].rstrip() + "\n[…]\n" + text[-350:].lstrip()


def _compact_strategy(row: TextbookObject | None, representation: ContextRepresentation) -> str | None:
    if representation is ContextRepresentation.FULL:
        return None
    if row is None:
        return "fallback_excerpt"
    if row.object_type == "proof":
        return "goal_key_steps_conclusion"
    if row.object_type in {"example", "exercise"}:
        return "conditions_construction_conclusion"
    if row.object_type in {"theorem", "lemma", "proposition", "corollary", "definition"}:
        return "statement_only"
    return "bounded_excerpt"


def _proof_skeleton(text: str) -> str:
    units = _sentence_units(text)
    if len(units) <= 5:
        return text
    cues = (
        "because",
        "therefore",
        "hence",
        "thus",
        "it follows",
        "since",
        "suppose",
        "choose",
        "由",
        "因此",
        "于是",
        "从而",
        "假设",
        "取",
    )
    middle = [unit for unit in units[1:-1] if any(cue in unit.casefold() for cue in cues)]
    selected = [units[0], *middle[:4], units[-1]]
    return "\n".join(f"{index}. {unit}" for index, unit in enumerate(dict.fromkeys(selected), 1))


def _example_compact(text: str) -> str:
    units = _sentence_units(text)
    if len(units) <= 5 or len(text) <= 1800:
        return text
    cues = ("let ", "take ", "choose ", "consider ", "令", "取", "构造", "设")
    construction = [unit for unit in units[1:-1] if any(cue in unit.casefold() for cue in cues)]
    selected = [units[0], *construction[:2], units[-1]]
    return "\n".join(dict.fromkeys(selected))


def _sentence_units(text: str) -> list[str]:
    return [value.strip() for value in re.split(r"(?<=[。！？.!?;；])\s+|\n+", text) if value.strip()]
