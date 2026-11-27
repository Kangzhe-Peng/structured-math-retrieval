"""块规范化与机械结构识别（规格 6.1、6.2）。

只做机械识别：标题层级、定义/定理/引理/命题/推论、证明起止、例子、
习题、明确编号、显式交叉引用。禁止在导入阶段写入“核心知识点 /
作者意图 / 例子作用 / 定理重要性 / 掌握度”。

v2.1：标签识别改用 retrieval.label_parser 的最长合法编号解析，
保留原始行（raw_text），并把置信度/歧义/原因写入 source_json。
"""

from __future__ import annotations

import re
from typing import Any

from structured_math_retrieval.models.document import BlockType, DocumentBlock
from structured_math_retrieval.retrieval.label_parser import LabelParseResult, parse_label
from structured_math_retrieval.retrieval.normalization import de_ligature

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_EXERCISES_HEADING_RE = re.compile(r"^(?:Exercises?|习题|练习)\s*$", re.IGNORECASE)
_NUMBERED_ITEM_RE = re.compile(r"^\s*(\d+)[.)]\s+(.+)$")

_KIND_TO_BLOCK_TYPE: dict[str, BlockType] = {
    "definition": BlockType.DEFINITION,
    "theorem": BlockType.THEOREM,
    "lemma": BlockType.LEMMA,
    "proposition": BlockType.PROPOSITION,
    "corollary": BlockType.COROLLARY,
    "example": BlockType.EXAMPLE,
    "remark": BlockType.REMARK,
    "exercise": BlockType.EXERCISE,
}

_PROOF_RE = re.compile(r"^\s*(?:Proof|证明)(?:\s+of\s+[^.]*)?\.?\s*", re.IGNORECASE)


def _detect_block_type_parsed(
    text: str, *, heading: str | None = None
) -> tuple[BlockType, str | None, LabelParseResult | None]:
    """识别定理族行；返回 (block_type, label, parse_result)。"""
    result = parse_label(text, heading=heading)
    if result is not None and result.kind is not None and result.number is not None:
        block_type = _KIND_TO_BLOCK_TYPE.get(result.kind)
        if block_type is not None:
            return block_type, result.canonical_label, result
    if _PROOF_RE.match(de_ligature(text)):
        return BlockType.PROOF, None, None
    return BlockType.PARAGRAPH, None, result


def _detect_block_type(text: str) -> tuple[BlockType, str | None]:
    """识别定理族行；返回 (block_type, label)。"""
    block_type, label, _ = _detect_block_type_parsed(text)
    return block_type, label


def _clean_numbered_label(number: str) -> str:
    return number.strip()


def normalize_markdown(md_text: str, *, book_id: str) -> list[DocumentBlock]:
    """Markdown → 机械块列表（页码初始为 0，由后续步骤分配）。"""
    blocks: list[DocumentBlock] = []
    heading_stack: list[str] = []
    order = 0
    lines = md_text.splitlines()
    i = 0
    n = len(lines)

    def push(
        block_type: BlockType,
        text: str,
        *,
        label: str | None = None,
        heading_path: list[str] | None = None,
        extra: dict | None = None,
        raw_text: str | None = None,
    ) -> None:
        nonlocal order
        blocks.append(
            DocumentBlock(
                id=f"p0-b{order}",
                book_id=book_id,
                page_start=0,
                page_end=0,
                order_index=order,
                block_type=block_type,
                label=label,
                heading_path=list(heading_path or heading_stack),
                text=text.strip(),
                raw_text=raw_text,
                source_json=extra,
            )
        )
        order += 1

    while i < n:
        line = lines[i].rstrip()
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            level = len(heading.group(1))
            title = heading.group(2).strip()
            # 更新标题栈：level 及以下清空，再加入自身
            while len(heading_stack) >= level:
                heading_stack.pop()
            heading_stack.append(title)
            push(
                BlockType.HEADING,
                title,
                heading_path=list(heading_stack[:-1]),
                extra={"heading_level": level, "markdown": True},
            )
            i += 1
            continue

        # 习题标题下的编号项：每个编号项是一个 EXERCISE 块
        if heading_stack and _EXERCISES_HEADING_RE.match(heading_stack[-1]):
            item = _NUMBERED_ITEM_RE.match(stripped)
            if item:
                push(
                    BlockType.EXERCISE,
                    stripped,
                    label=f"Exercise {_clean_numbered_label(item.group(1))}",
                    heading_path=list(heading_stack),
                    extra={"markdown": True},
                )
                i += 1
                continue

        block_type, label, parse_result = _detect_block_type_parsed(
            stripped, heading=heading_stack[-1] if heading_stack else None
        )
        if block_type is BlockType.EXERCISE and label is None:
            # 习题标题行本身不编号：作为 HEADING 处理
            push(BlockType.HEADING, stripped, heading_path=list(heading_stack))
            i += 1
            continue

        # 收集连续行（到下一个标题 / 定理族行 / 空行为止）
        body = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if not nxt:
                break
            if _HEADING_RE.match(nxt):
                break
            nxt_type, _ = _detect_block_type(nxt)
            if nxt_type in {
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
                break
            body.append(nxt)
            i += 1
        extra: dict | None = {"markdown": True}
        raw_text: str | None = None
        if parse_result is not None and (parse_result.kind is not None or parse_result.ambiguity):
            extra = {"markdown": True, "label_parse": parse_result.model_dump()}
            raw_text = stripped
        push(block_type, "\n".join(body), label=label, extra=extra, raw_text=raw_text)

    return blocks


def assign_pages_from_pdf(
    blocks: list[DocumentBlock],
    page_texts: list[str],
) -> tuple[list[DocumentBlock], list[str]]:
    """用 PDF 每页文本把块分配到页码（确定性机械匹配）。"""
    normalized_pages = [_normalize_text(t) for t in page_texts]
    warnings: list[str] = []
    result: list[DocumentBlock] = []
    for block in blocks:
        page = block.page_start if block.page_start > 0 else 0
        if page == 0:
            signature = _signature(block.text)
            if signature:
                for idx, page_text in enumerate(normalized_pages):
                    if signature in page_text:
                        page = idx + 1
                        break
                if page == 0:
                    warnings.append(f"块 {block.id} 无法匹配任何 PDF 页：{block.text[:40]!r}")
        new_block = block.model_copy(
            update={
                "id": f"p{page}-b{block.order_index}",
                "page_start": page,
                "page_end": page,
            }
        )
        result.append(new_block)
    return result, warnings


def assign_pages_from_content_list(
    blocks: list[DocumentBlock],
    content_entries: list[Any],
) -> tuple[list[DocumentBlock], list[str]]:
    """用 MinerU content_list 的 page_idx 给文本块分配页码。"""
    page_map: dict[str, int] = {}
    for entry in content_entries:
        if not isinstance(entry, dict):
            continue
        page_idx = entry.get("page_idx")
        text = entry.get("text")
        if isinstance(page_idx, int) and isinstance(text, str):
            page_map[_signature(text)] = page_idx + 1
    warnings: list[str] = []
    result: list[DocumentBlock] = []
    for block in blocks:
        page = block.page_start
        if page == 0:
            sig = _signature(block.text)
            page = page_map.get(sig, 0)
            if page == 0:
                warnings.append(f"块 {block.id} 无 page_idx 匹配：{block.text[:40]!r}")
        result.append(
            block.model_copy(update={"id": f"p{page}-b{block.order_index}", "page_start": page, "page_end": page})
        )
    return result, warnings


def _normalize_text(text: str) -> str:
    text = de_ligature(text)
    return " ".join(text.split()).lower()


def _signature(text: str) -> str:
    normalized = _normalize_text(text)
    if len(normalized) >= 24:
        return normalized[:24]
    return normalized
