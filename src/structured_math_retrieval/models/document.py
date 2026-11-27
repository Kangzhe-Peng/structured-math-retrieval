"""教材块模型。

只保存机械结构，不预先判断语义作用（规格 4.1）。
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class BlockType(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    DEFINITION = "definition"
    THEOREM = "theorem"
    LEMMA = "lemma"
    PROPOSITION = "proposition"
    COROLLARY = "corollary"
    PROOF = "proof"
    EXAMPLE = "example"
    REMARK = "remark"
    EXERCISE = "exercise"
    FORMULA = "formula"
    FIGURE = "figure"
    UNKNOWN = "unknown"


class DocumentBlock(BaseModel):
    """教材中的一个连续块。

    机械结构字段保持忠实于来源；语义解读由后续阶段（检索/评分）负责。
    """

    id: str
    book_id: str
    page_start: int
    page_end: int
    order_index: int
    block_type: BlockType
    label: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    text: str
    raw_text: str | None = None
    bbox: list[float] | None = None
    source_json: dict | None = None
