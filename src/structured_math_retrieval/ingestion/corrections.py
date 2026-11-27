"""人工结构修正（规格 6.3）。

任何重新解析不得覆盖人工修正：修正文件持久化到 data/corrections/<book_id>.yaml，
每次导入后确定性重新应用。
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError

from structured_math_retrieval.config import Settings
from structured_math_retrieval.ingestion.errors import CorrectionError
from structured_math_retrieval.ingestion.structure import ChapterSpec
from structured_math_retrieval.models.document import BlockType, DocumentBlock


class ChapterOverride(BaseModel):
    chapter_id: str
    title: str | None = None
    start_page: int | None = None
    end_page: int | None = None


class BlockOverride(BaseModel):
    block_id: str
    block_type: BlockType | None = None
    label: str | None = None


class StructureCorrectionFile(BaseModel):
    book_id: str
    chapter_overrides: list[ChapterOverride] = Field(default_factory=list)
    block_overrides: list[BlockOverride] = Field(default_factory=list)
    merge_blocks: list[list[str]] = Field(default_factory=list)


def parse_corrections(text: str) -> StructureCorrectionFile:
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise CorrectionError(f"修正 YAML 解析失败: {exc}") from exc
    try:
        return StructureCorrectionFile.model_validate(data)
    except ValidationError as exc:
        raise CorrectionError(f"修正文件字段非法: {exc}") from exc


def corrections_path(settings: Settings, book_id: str) -> Path:
    return settings.corrections_dir / f"{book_id}.yaml"


def load_corrections(settings: Settings, book_id: str) -> StructureCorrectionFile | None:
    path = corrections_path(settings, book_id)
    if not path.exists():
        return None
    return parse_corrections(path.read_text(encoding="utf-8"))


def save_corrections(settings: Settings, book_id: str, corrections: StructureCorrectionFile) -> Path:
    path = corrections_path(settings, book_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(
        yaml.safe_dump(corrections.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return path


def apply_corrections(
    blocks: list[DocumentBlock],
    corrections: StructureCorrectionFile,
) -> list[DocumentBlock]:
    """应用块级修正（类型/标签覆盖、合并块）。返回新列表，不修改原块。"""
    by_id = {block.id: block for block in blocks}
    overrides = {o.block_id: o for o in corrections.block_overrides}
    result: list[DocumentBlock] = []
    merged_out: set[str] = set()

    # 合并块：首块保留，其余移除
    for group in corrections.merge_blocks:
        if len(group) < 2:
            continue
        first = by_id.get(group[0])
        if first is None:
            continue
        parts = [first.text]
        page_end = first.page_end
        for other_id in group[1:]:
            other = by_id.get(other_id)
            if other is None:
                continue
            parts.append(other.text)
            page_end = max(page_end, other.page_end)
            merged_out.add(other_id)
        by_id[first.id] = first.model_copy(update={"text": "\n\n".join(parts), "page_end": page_end})

    for block in blocks:
        if block.id in merged_out:
            continue
        override = overrides.get(block.id)
        if override is None:
            result.append(block)
            continue
        update: dict = {}
        if override.block_type is not None:
            update["block_type"] = override.block_type
        if override.label is not None:
            update["label"] = override.label
        result.append(block.model_copy(update=update) if update else block)
    return result


def apply_chapter_overrides(
    chapters: list[ChapterSpec],
    corrections: StructureCorrectionFile,
) -> list[ChapterSpec]:
    overrides = {o.chapter_id: o for o in corrections.chapter_overrides}
    result: list[ChapterSpec] = []
    for chapter in chapters:
        override = overrides.get(chapter.chapter_id)
        if override is None:
            result.append(chapter)
            continue
        result.append(
            ChapterSpec(
                chapter_id=chapter.chapter_id,
                index=chapter.index,
                title=override.title or chapter.title,
                start_page=override.start_page or chapter.start_page,
                end_page=override.end_page or chapter.end_page,
                source_heading_id=chapter.source_heading_id,
            )
        )
    return result
