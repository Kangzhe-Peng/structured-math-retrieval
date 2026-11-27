"""章节/小节索引与结构审查报告（规格 6.1、6.2）。"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from pydantic import BaseModel

from structured_math_retrieval.models.document import BlockType, DocumentBlock

_NUMBER_PREFIX_RE = re.compile(
    r"^(?:(?:Chapter|Appendix)\s+[\dA-Za-z]+|第[零〇一二三四五六七八九十百两0-9]+章)\s*[.:：]?\s*",
    re.IGNORECASE,
)
_SECTION_PREFIX_RE = re.compile(r"^\s*(?:§\s*)?\d+(?:\.\d+)*\s+", re.IGNORECASE)
_SECTION_CHAPTER_RE = re.compile(r"^\s*(\d+)\.\d+(?:\.\d+)*\s+")


@dataclass
class ChapterSpec:
    chapter_id: str
    index: int
    title: str
    start_page: int
    end_page: int
    source_heading_id: str | None = None


@dataclass
class SectionSpec:
    section_id: str
    chapter_id: str
    index: int
    title: str
    start_page: int
    end_page: int


class StructureReviewReport(BaseModel):
    book_id: str
    total_blocks: int = 0
    counts_by_type: dict[str, int] = {}
    chapters: int = 0
    sections: int = 0
    labels: list[str] = []
    unassigned_pages: list[str] = []
    unlabeled_theorem_like: list[str] = []
    duplicate_labels: list[str] = []
    warnings: list[str] = []

    def to_text(self) -> str:
        lines = [
            f"教材 {self.book_id} 结构审查报告",
            f"块总数：{self.total_blocks}；章节：{self.chapters}；小节：{self.sections}",
            f"类型分布：{dict(sorted(self.counts_by_type.items()))}",
        ]
        if self.labels:
            lines.append(f"编号对象：{len(self.labels)} 个（前 20：{self.labels[:20]}）")
        if self.unassigned_pages:
            lines.append(f"⚠ 未分配页码的块：{len(self.unassigned_pages)}")
        if self.unlabeled_theorem_like:
            lines.append(f"⚠ 无编号的定理族块：{len(self.unlabeled_theorem_like)}")
        if self.duplicate_labels:
            lines.append(f"⚠ 重复编号：{self.duplicate_labels[:20]}")
        for warning in self.warnings[:20]:
            lines.append(f"- {warning}")
        return "\n".join(lines)


def _heading_level(block: DocumentBlock) -> int:
    extra = block.source_json or {}
    level = extra.get("heading_level")
    if isinstance(level, int):
        return level
    entry = extra.get("entry")
    if isinstance(entry, dict):
        content = entry.get("content")
        if isinstance(content, dict) and isinstance(content.get("level"), int):
            mineru_level = int(content["level"])
            # MinerU reports many printed book headings as level 2. Promote
            # explicit chapter headings so numbered sections can be assigned.
            if re.match(
                r"^\s*(?:Chapter\s+\d+|第\s*[零一二三四五六七八九十百0-9]+\s*章)",
                block.text,
                re.IGNORECASE,
            ):
                return 1
            return mineru_level
    return 2


def clean_heading_title(text: str) -> str:
    cleaned = _NUMBER_PREFIX_RE.sub("", text)
    cleaned = _SECTION_PREFIX_RE.sub("", cleaned)
    return cleaned.strip() or text.strip()


def build_chapter_sections(
    blocks: list[DocumentBlock],
    *,
    book_id: str,
    namespace_ids: bool = True,
) -> tuple[list[ChapterSpec], list[SectionSpec]]:
    """从 HEADING 块建立章节/小节（level1=章，level2=节）。"""
    headings = [b for b in blocks if b.block_type is BlockType.HEADING]
    chapter_blocks: list[DocumentBlock] = []
    section_blocks: list[DocumentBlock] = []
    for heading in headings:
        level = _heading_level(heading)
        if level == 1:
            chapter_blocks.append(heading)
        elif level == 2:
            section_blocks.append(heading)

    if _should_infer_numbered_chapters(chapter_blocks, section_blocks):
        chapters = _inferred_numbered_chapters(
            blocks,
            section_blocks,
            chapter_blocks,
            book_id=book_id,
            namespace_ids=namespace_ids,
        )
    else:
        chapters = _explicit_chapters(blocks, chapter_blocks, book_id=book_id, namespace_ids=namespace_ids)

    sections: list[SectionSpec] = []
    for heading in section_blocks:
        page = heading.page_start if heading.page_start > 0 else 1
        chapter = _chapter_for_page(chapters, page)
        if chapter is None:
            continue
        sections.append(
            SectionSpec(
                section_id=f"{chapter.chapter_id}-s{_next_section_index(sections, chapter.chapter_id):02d}",
                chapter_id=chapter.chapter_id,
                index=_next_section_index(sections, chapter.chapter_id),
                title=clean_heading_title(heading.text),
                start_page=page,
                end_page=page,
            )
        )
    # 小节 end_page：同章下一个小节前/章末
    for chapter in chapters:
        chapter_sections = [s for s in sections if s.chapter_id == chapter.chapter_id]
        for idx, section in enumerate(chapter_sections):
            if idx + 1 < len(chapter_sections):
                next_section = chapter_sections[idx + 1]
                section.end_page = max(section.start_page, next_section.start_page - 1)
            else:
                section.end_page = max(section.start_page, chapter.end_page)
    return chapters, sections


def _explicit_chapters(
    blocks: list[DocumentBlock],
    chapter_blocks: list[DocumentBlock],
    *,
    book_id: str,
    namespace_ids: bool,
) -> list[ChapterSpec]:
    chapters: list[ChapterSpec] = []
    for idx, heading in enumerate(chapter_blocks):
        start = heading.page_start if heading.page_start > 0 else 1
        end = start
        if idx + 1 < len(chapter_blocks):
            nxt = chapter_blocks[idx + 1]
            if nxt.page_start > 0:
                end = max(end, nxt.page_start - 1)
        else:
            last_page = max((b.page_end for b in blocks if b.page_end > 0), default=start)
            end = max(end, last_page)
        chapter_id = f"{book_id}-ch{idx + 1:02d}" if namespace_ids else f"ch{idx + 1:02d}"
        chapters.append(
            ChapterSpec(
                chapter_id=chapter_id,
                index=idx + 1,
                title=clean_heading_title(heading.text),
                start_page=start,
                end_page=end,
                source_heading_id=heading.id,
            )
        )
    return chapters


def _should_infer_numbered_chapters(chapter_blocks: list[DocumentBlock], section_blocks: list[DocumentBlock]) -> bool:
    numbered = [block for block in section_blocks if _SECTION_CHAPTER_RE.match(block.text)]
    groups = {match.group(1) for block in numbered if (match := _SECTION_CHAPTER_RE.match(block.text))}
    return len(groups) >= 2 and (
        not chapter_blocks
        or min(block.page_start for block in numbered) < min(block.page_start for block in chapter_blocks)
    )


def _inferred_numbered_chapters(
    blocks: list[DocumentBlock],
    section_blocks: list[DocumentBlock],
    explicit_chapter_blocks: list[DocumentBlock],
    *,
    book_id: str,
    namespace_ids: bool,
) -> list[ChapterSpec]:
    first_by_number: dict[int, DocumentBlock] = {}
    for block in section_blocks:
        match = _SECTION_CHAPTER_RE.match(block.text)
        if match:
            first_by_number.setdefault(int(match.group(1)), block)
    starts = sorted(first_by_number.items(), key=lambda value: value[1].page_start)
    last_page = max((block.page_end for block in blocks if block.page_end > 0), default=1)
    trailing_explicit = [
        block for block in explicit_chapter_blocks if starts and block.page_start > starts[-1][1].page_start
    ]
    boundaries = [block.page_start for _, block in starts]
    if trailing_explicit:
        boundaries.append(min(block.page_start for block in trailing_explicit))
    chapters: list[ChapterSpec] = []
    for index, (number, heading) in enumerate(starts):
        end = boundaries[index + 1] - 1 if index + 1 < len(boundaries) else last_page
        chapter_id = f"{book_id}-ch{number:02d}" if namespace_ids else f"ch{number:02d}"
        chapters.append(
            ChapterSpec(
                chapter_id=chapter_id,
                index=number,
                title=f"Chapter {number}",
                start_page=heading.page_start,
                end_page=max(heading.page_start, end),
                source_heading_id=None,
            )
        )
    offset = max(first_by_number, default=0)
    for extra_index, heading in enumerate(sorted(trailing_explicit, key=lambda value: value.page_start), 1):
        index = offset + extra_index
        chapter_id = f"{book_id}-ch{index:02d}" if namespace_ids else f"ch{index:02d}"
        chapters.append(
            ChapterSpec(
                chapter_id=chapter_id,
                index=index,
                title=clean_heading_title(heading.text),
                start_page=heading.page_start,
                end_page=last_page,
                source_heading_id=heading.id,
            )
        )
    return chapters


def _next_section_index(sections: list[SectionSpec], chapter_id: str) -> int:
    return len([s for s in sections if s.chapter_id == chapter_id]) + 1


def _chapter_for_page(chapters: list[ChapterSpec], page: int) -> ChapterSpec | None:
    for chapter in chapters:
        if chapter.start_page <= page <= chapter.end_page:
            return chapter
    return None


def extract_labels(blocks: list[DocumentBlock]) -> list[DocumentBlock]:
    """给没有 label 的定理族块补上机械编号标签。"""
    from structured_math_retrieval.ingestion.normalize import _detect_block_type

    theorem_family = {
        BlockType.THEOREM,
        BlockType.DEFINITION,
        BlockType.LEMMA,
        BlockType.PROPOSITION,
        BlockType.COROLLARY,
        BlockType.EXAMPLE,
        BlockType.REMARK,
        BlockType.EXERCISE,
    }
    result: list[DocumentBlock] = []
    for block in blocks:
        label = block.label
        if label is None and block.block_type in theorem_family:
            detected, detected_label = _detect_block_type(block.text)
            if detected_label is not None and detected is block.block_type:
                label = detected_label
        result.append(block.model_copy(update={"label": label}) if label is not None else block)
    return result


def build_review_report(
    *,
    book_id: str,
    blocks: list[DocumentBlock],
    chapters: list[ChapterSpec],
    sections: list[SectionSpec],
    warnings: list[str] | None = None,
) -> StructureReviewReport:
    counts = Counter(block.block_type.value for block in blocks)
    labels = [b.label for b in blocks if b.label]
    duplicate_labels = [label for label, count in Counter(labels).items() if count > 1]
    theorem_family = {
        BlockType.THEOREM,
        BlockType.DEFINITION,
        BlockType.LEMMA,
        BlockType.PROPOSITION,
        BlockType.COROLLARY,
        BlockType.EXAMPLE,
        BlockType.REMARK,
        BlockType.EXERCISE,
    }
    unlabeled = [f"{b.id}: {b.text[:50]}" for b in blocks if b.block_type in theorem_family and not b.label]
    unassigned = [b.id for b in blocks if b.page_start < 1]
    return StructureReviewReport(
        book_id=book_id,
        total_blocks=len(blocks),
        counts_by_type=dict(counts),
        chapters=len(chapters),
        sections=len(sections),
        labels=labels,
        unassigned_pages=unassigned,
        unlabeled_theorem_like=unlabeled,
        duplicate_labels=duplicate_labels,
        warnings=warnings or [],
    )
