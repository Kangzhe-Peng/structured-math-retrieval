"""内置 PDF 文本解析适配器（无 MinerU 时可用）。

基于 PyMuPDF 的字体大小做机械标题识别：
- `Chapter N` / `Appendix X`（≥13pt）→ 章标题（level 1，合并紧随其后的大字号标题行）；
- `N.M[.K] 标题`（≥11pt）→ 节/小节标题（level 2/3）；
- 正文（<11pt）→ 段落；按“定理族编号行”机械识别 Definition/Theorem/…
页码精确来自 PDF 页面本身。
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pymupdf as fitz

from structured_math_retrieval.ingestion.base import ParsedDocument
from structured_math_retrieval.ingestion.normalize import _detect_block_type
from structured_math_retrieval.models.document import BlockType, DocumentBlock

logger = logging.getLogger(__name__)

_CHAPTER_RE = re.compile(
    r"^\s*(?:(?:Chapter|Appendix|Part)\s+[0-9A-Za-z]+|第[零〇一二三四五六七八九十百两0-9]+章)\s*$",
    re.IGNORECASE,
)
_SECTION_RE = re.compile(r"^\s*(?:§\s*)?(?P<number>\d+(?:\.\d+){1,2})\s*(?P<title>\S.*)?$", re.IGNORECASE)
_DIGITS_RE = re.compile(r"^\s*\d+\s*$")


class PdfTextAdapter:
    """PyMuPDF 机械解析适配器。"""

    async def parse_pdf(self, pdf_path: Path, *, work_dir: Path) -> ParsedDocument:
        del work_dir  # 页面图片渲染由 book_service 单独处理
        document = fitz.open(str(pdf_path))
        try:
            blocks: list[DocumentBlock] = []
            warnings: list[str] = []
            heading_stack: list[str] = []
            emitted_labels: set[str] = set()
            order = 0
            buffer: list[tuple[int, str]] = []

            def flush() -> None:
                nonlocal order
                if not buffer:
                    return
                page = buffer[0][0]
                text = " ".join(t for _, t in buffer)
                block_type, label = _detect_block_type(text)
                if label is not None and label in emitted_labels:
                    block_type = BlockType.PARAGRAPH
                    label = None
                elif label is not None:
                    emitted_labels.add(label)
                blocks.append(
                    DocumentBlock(
                        id=f"p{page}-b{order}",
                        book_id="",
                        page_start=page,
                        page_end=page,
                        order_index=order,
                        block_type=block_type,
                        label=label,
                        heading_path=list(heading_stack),
                        text=text.strip(),
                        source_json={"adapter": "pdf_text"},
                    )
                )
                order += 1
                buffer.clear()

            stream: list[tuple[int, str, float]] = []
            for page_no in range(document.page_count):
                stream.extend(self._page_lines(document[page_no], page_no + 1, warnings))

            idx = 0
            while idx < len(stream):
                line_page, text, size = stream[idx]
                stripped = text.strip()
                if not stripped:
                    idx += 1
                    continue
                if _CHAPTER_RE.match(stripped):
                    flush()
                    title = stripped
                    # 合并紧随其后的大字号标题行（章名）
                    if idx + 1 < len(stream) and stream[idx + 1][2] >= 15.0:
                        title = f"{stripped} {stream[idx + 1][1].strip()}"
                        idx += 1
                    heading_stack = [title]
                    blocks.append(
                        DocumentBlock(
                            id=f"p{line_page}-b{order}",
                            book_id="",
                            page_start=line_page,
                            page_end=line_page,
                            order_index=order,
                            block_type=BlockType.HEADING,
                            heading_path=[],
                            text=title,
                            source_json={"heading_level": 1, "adapter": "pdf_text"},
                        )
                    )
                    order += 1
                    idx += 1
                    continue
                section_match = _SECTION_RE.match(stripped) if size >= 11.0 else None
                if section_match is not None:
                    flush()
                    number = section_match.group("number")
                    title = (section_match.group("title") or "").strip()
                    if not title and idx + 1 < len(stream):
                        next_page, next_text, next_size = stream[idx + 1]
                        if next_page == line_page and next_size >= 11.0:
                            title = next_text.strip()
                            idx += 1
                    heading_text = f"{number} {title}".strip()
                    level = 3 if number.count(".") >= 2 else 2
                    if level == 2 and (not heading_stack or _SECTION_RE.match(heading_stack[0]) is not None):
                        # Some books print only ``N.M`` running section headings and omit
                        # a literal ``Chapter N`` line. In that layout the previous section
                        # must not become the parent of the next one.
                        heading_stack.clear()
                    else:
                        while len(heading_stack) >= level:
                            heading_stack.pop()
                    heading_stack.append(heading_text)
                    blocks.append(
                        DocumentBlock(
                            id=f"p{line_page}-b{order}",
                            book_id="",
                            page_start=line_page,
                            page_end=line_page,
                            order_index=order,
                            block_type=BlockType.HEADING,
                            heading_path=list(heading_stack[:-1]),
                            text=heading_text,
                            source_json={
                                "heading_level": level,
                                "adapter": "pdf_text",
                                "raw_heading": stripped,
                            },
                        )
                    )
                    order += 1
                    idx += 1
                    continue
                detected, _ = _detect_block_type(stripped)
                if detected in {
                    BlockType.THEOREM,
                    BlockType.DEFINITION,
                    BlockType.LEMMA,
                    BlockType.PROPOSITION,
                    BlockType.COROLLARY,
                    BlockType.EXAMPLE,
                    BlockType.REMARK,
                    BlockType.PROOF,
                    BlockType.EXERCISE,
                }:
                    flush()
                buffer.append((line_page, text))
                idx += 1
            flush()
            return ParsedDocument(
                book_id="",
                page_count=document.page_count,
                blocks=blocks,
                warnings=warnings,
            )
        finally:
            document.close()

    def _page_lines(self, page: fitz.Page, page_no: int, warnings: list[str]) -> list[tuple[int, str, float]]:
        """抽取 (页码, 文本, 最大字号) 行；过滤页眉/页码。"""
        lines: list[tuple[int, str, float]] = []
        try:
            raw = page.get_text("dict")
        except Exception as exc:
            warnings.append(f"第 {page_no} 页 dict 提取失败: {exc}")
            return lines
        for block in raw.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                text = "".join(span.get("text", "") for span in spans)
                stripped = text.strip()
                if not stripped:
                    continue
                if _DIGITS_RE.match(stripped):
                    continue
                max_size = max((span.get("size", 0) for span in spans), default=0)
                bbox = line.get("bbox") or block.get("bbox")
                if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                    top = float(bbox[1])
                    bottom = float(bbox[3])
                    if max_size <= 9.5 and (bottom <= page.rect.height * 0.08 or top >= page.rect.height * 0.9):
                        continue
                lines.append((page_no, text, max_size))
        return lines
