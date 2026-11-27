"""Structure-aware chunks for lexical and embedding indexes."""

from __future__ import annotations

import re
from hashlib import sha256

from pydantic import BaseModel, Field

from structured_math_retrieval.models.document import BlockType, DocumentBlock

_BOUNDARY = re.compile(r"(?<=[。！？.!?;；])\s+|\n{2,}")
_ATOMIC_TYPES = {
    BlockType.DEFINITION,
    BlockType.THEOREM,
    BlockType.LEMMA,
    BlockType.PROPOSITION,
    BlockType.COROLLARY,
    BlockType.EXAMPLE,
    BlockType.EXERCISE,
}


class RetrievalChunk(BaseModel):
    id: str
    book_id: str
    block_ids: list[str] = Field(min_length=1)
    text: str
    raw_text: str | None = None
    label: str | None = None
    block_type: BlockType
    heading_path: list[str] = Field(default_factory=list)
    page_start: int
    page_end: int
    part_index: int = 0
    part_count: int = 1


def build_retrieval_chunks(
    blocks: list[DocumentBlock], *, max_chars: int = 1400, overlap_chars: int = 160
) -> list[RetrievalChunk]:
    """Split inside a semantic block, never across theorem/lemma boundaries."""

    if max_chars < 200:
        raise ValueError("max_chars must be at least 200")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap < max_chars")
    chunks: list[RetrievalChunk] = []
    for block in sorted(blocks, key=lambda item: item.order_index):
        prefix = _metadata_prefix(block)
        available = max(200, max_chars - len(prefix))
        parts = _split_text(block.text.strip(), available, overlap_chars)
        count = len(parts)
        for index, part in enumerate(parts):
            text = f"{prefix}\n{part}" if prefix else part
            chunk_id = sha256(f"{block.book_id}\0{block.id}\0{index}\0{text}".encode()).hexdigest()[:32]
            chunks.append(
                RetrievalChunk(
                    id=chunk_id,
                    book_id=block.book_id,
                    block_ids=[block.id],
                    text=text,
                    raw_text=block.raw_text if count == 1 else None,
                    label=block.label,
                    block_type=block.block_type,
                    heading_path=block.heading_path,
                    page_start=block.page_start,
                    page_end=block.page_end,
                    part_index=index,
                    part_count=count,
                )
            )
    return chunks


def _metadata_prefix(block: DocumentBlock) -> str:
    pieces = [*block.heading_path]
    if block.label:
        pieces.append(block.label)
    elif block.block_type in _ATOMIC_TYPES:
        pieces.append(block.block_type.value)
    return " > ".join(piece.strip() for piece in pieces if piece.strip())


def _split_text(text: str, limit: int, overlap: int) -> list[str]:
    if not text:
        return [""]
    if len(text) <= limit:
        return [text]
    units = [unit.strip() for unit in _BOUNDARY.split(text) if unit.strip()]
    if len(units) == 1:
        units = [text[index : index + limit] for index in range(0, len(text), limit)]
    parts: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current} {unit}".strip()
        if current and len(candidate) > limit:
            parts.append(current)
            tail = current[-overlap:].lstrip() if overlap else ""
            current = f"{tail} {unit}".strip()
            while len(current) > limit:
                parts.append(current[:limit])
                current = current[max(1, limit - overlap) :]
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts
