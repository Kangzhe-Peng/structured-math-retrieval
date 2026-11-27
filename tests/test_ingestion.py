"""教材规范化 / 结构 / 修正单元测试（Phase 2）。"""

from __future__ import annotations

from structured_math_retrieval.ingestion.corrections import (
    apply_chapter_overrides,
    apply_corrections,
    parse_corrections,
)
from structured_math_retrieval.ingestion.normalize import assign_pages_from_pdf, normalize_markdown
from structured_math_retrieval.ingestion.pdf_text_adapter import PdfTextAdapter
from structured_math_retrieval.ingestion.structure import (
    build_chapter_sections,
    build_review_report,
    extract_labels,
)
from structured_math_retrieval.models.document import BlockType

MD = """# Chapter 1 Introduction

## 1.1 Basics

Definition 1.1. A thing is an object.

Theorem 1.2. Every thing is nice.

Proof. By definition.

## 1.2 Examples

Example 1.1. A nice thing.

## Exercises

1. Prove that things are nice.
2. Give an example.
"""


def test_normalize_markdown_structure() -> None:
    blocks = normalize_markdown(MD, book_id="b1")
    by_type = {b.block_type for b in blocks}
    assert BlockType.HEADING in by_type
    assert BlockType.DEFINITION in by_type
    assert BlockType.THEOREM in by_type
    assert BlockType.PROOF in by_type
    assert BlockType.EXAMPLE in by_type
    assert BlockType.EXERCISE in by_type

    theorem = next(b for b in blocks if b.block_type is BlockType.THEOREM)
    assert theorem.label == "Theorem 1.2"
    assert theorem.heading_path == ["Chapter 1 Introduction", "1.1 Basics"]

    exercises = [b for b in blocks if b.block_type is BlockType.EXERCISE]
    assert len(exercises) == 2


def test_normalize_orders_blocks() -> None:
    blocks = normalize_markdown(MD, book_id="b1")
    order = [b.order_index for b in blocks]
    assert order == sorted(order)
    assert blocks[0].block_type is BlockType.HEADING


def test_assign_pages_from_pdf() -> None:
    blocks = normalize_markdown(MD, book_id="b1")
    pages = [
        "Chapter 1 Introduction  1.1 Basics  Definition 1.1. A thing is an object.",
        "Theorem 1.2. Every thing is nice.  Proof. By definition.  1.2 Examples",
        "Example 1.1. A nice thing.  Exercises  1. Prove that things are nice.  2. Give an example.",
    ]
    assigned, warnings = assign_pages_from_pdf(blocks, pages)
    assert assigned[0].page_start == 1
    theorem = next(b for b in assigned if b.block_type is BlockType.THEOREM)
    assert theorem.page_start == 2
    assert theorem.id.startswith("p2-")
    assert len(warnings) == 0


def test_assign_pages_warns_when_unmatched() -> None:
    blocks = normalize_markdown(MD, book_id="b1")
    assigned, warnings = assign_pages_from_pdf(blocks, ["totally different text"])
    assert warnings
    assert all(b.page_start == 0 for b in assigned)


def test_build_chapter_sections() -> None:
    blocks = normalize_markdown(MD, book_id="b1")
    chapters, sections = build_chapter_sections(blocks, book_id="b1")
    assert len(chapters) == 1
    assert chapters[0].title == "Introduction"
    assert len(sections) == 3
    assert sections[0].chapter_id == "b1-ch01"


def test_extract_labels_and_review() -> None:
    blocks = normalize_markdown(MD, book_id="b1")
    blocks = extract_labels(blocks)
    chapters, sections = build_chapter_sections(blocks, book_id="b1")
    report = build_review_report(book_id="b1", blocks=blocks, chapters=chapters, sections=sections)
    assert report.total_blocks == len(blocks)
    assert report.chapters == 1
    assert report.labels
    assert "Theorem 1.2" in report.labels
    assert report.unassigned_pages  # 未分配页码时会提示
    text = report.to_text()
    assert "结构审查报告" in text


def test_corrections_apply_and_merge() -> None:
    blocks = normalize_markdown(MD, book_id="b1")
    yaml_text = """
book_id: b1
block_overrides:
  - block_id: p0-b2
    block_type: theorem
    label: Theorem 9.9
chapter_overrides:
  - chapter_id: b1-ch01
    title: Renamed Chapter
    start_page: 3
    end_page: 10
"""
    corrections = parse_corrections(yaml_text)
    assert corrections.book_id == "b1"
    corrected = apply_corrections(blocks, corrections)
    target = next(b for b in corrected if b.id == "p0-b2")
    assert target.block_type is BlockType.THEOREM
    assert target.label == "Theorem 9.9"

    # 合并块（定理 + 证明）
    merge_yaml = "book_id: b1\nmerge_blocks:\n  - [p0-b3, p0-b4]\n"
    merged = apply_corrections(blocks, parse_corrections(merge_yaml))
    ids = [b.id for b in merged]
    assert "p0-b4" not in ids
    first = next(b for b in merged if b.id == "p0-b3")
    assert "Theorem 1.2" in first.text


def test_corrections_chapter_override() -> None:
    from structured_math_retrieval.ingestion.structure import ChapterSpec

    chapters = [ChapterSpec(chapter_id="ch01", index=1, title="Old", start_page=1, end_page=5)]
    corrections = parse_corrections("book_id: b1\nchapter_overrides:\n  - chapter_id: ch01\n    title: New Title\n")
    updated = apply_chapter_overrides(chapters, corrections)
    assert updated[0].title == "New Title"


async def test_pdf_adapter_supports_chinese_chapters_and_section_symbols(tmp_path) -> None:
    import fitz

    pdf = tmp_path / "chinese-structure.pdf"
    document = fitz.open()
    document.new_page()
    document.save(pdf)
    document.close()

    class ChineseStructureAdapter(PdfTextAdapter):
        def _page_lines(self, page, page_no, warnings):
            del page, warnings
            return [
                (page_no, "第零章", 24.8),
                (page_no, "预备知识", 17.2),
                (page_no, "§ 0.1", 13.9),
                (page_no, "集合初步", 13.9),
                (page_no, "§ 0.1.1", 13.0),
                (page_no, "集及其运算", 13.0),
                (page_no, "定义1.1. 设 E 为一个集合。", 10.9),
            ]

    parsed = await ChineseStructureAdapter().parse_pdf(pdf, work_dir=tmp_path)
    chapters, sections = build_chapter_sections(parsed.blocks, book_id="b-cn")

    assert [chapter.title for chapter in chapters] == ["预备知识"]
    assert [section.title for section in sections] == ["集合初步"]
    definition = next(block for block in parsed.blocks if block.block_type is BlockType.DEFINITION)
    assert definition.label == "Definition 1.1"
    assert definition.heading_path == ["第零章 预备知识", "0.1 集合初步", "0.1.1 集及其运算"]


async def test_pdf_adapter_treats_repeated_labels_as_references(tmp_path) -> None:
    import fitz

    pdf = tmp_path / "repeated-reference.pdf"
    document = fitz.open()
    document.new_page()
    document.save(pdf)
    document.close()

    class RepeatedReferenceAdapter(PdfTextAdapter):
        def _page_lines(self, page, page_no, warnings):
            del page, warnings
            return [
                (page_no, "Chapter 1", 14.0),
                (page_no, "Results", 17.0),
                (page_no, "Theorem 1.1. Every widget is red.", 10.9),
                (page_no, "Theorem 1.1 (i) gives the desired estimate.", 10.9),
            ]

    parsed = await RepeatedReferenceAdapter().parse_pdf(pdf, work_dir=tmp_path)
    matching = [block for block in parsed.blocks if block.label == "Theorem 1.1"]

    assert len(matching) == 1
    assert any(block.block_type is BlockType.PARAGRAPH and "desired estimate" in block.text for block in parsed.blocks)
