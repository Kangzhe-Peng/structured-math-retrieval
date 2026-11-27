"""v2.1 导入接线测试：最长编号回归、raw_text 保留、source_json 不确定性元数据。"""

from __future__ import annotations

from structured_math_retrieval.ingestion.normalize import _detect_block_type, normalize_markdown
from structured_math_retrieval.models.document import BlockType


def test_detect_theorem_1_4_weyl_label() -> None:
    block_type, label = _detect_block_type("Theorem 1.4 (Weyl)")
    assert block_type is BlockType.THEOREM
    assert label == "Theorem 1.4"


def test_detect_lemma_without_trailing_period() -> None:
    block_type, label = _detect_block_type("Lemma 1.1")
    assert block_type is BlockType.LEMMA
    assert label == "Lemma 1.1"


def test_normalize_markdown_preserves_raw_and_metadata() -> None:
    md = "# Chapter 1\n\nTheorem 1.4 (Weyl). Every bounded operator on a Hilbert space ...\n"
    blocks = normalize_markdown(md, book_id="b1")
    theorem = next(b for b in blocks if b.block_type is BlockType.THEOREM)
    assert theorem.label == "Theorem 1.4"
    assert theorem.raw_text == "Theorem 1.4 (Weyl). Every bounded operator on a Hilbert space ..."
    meta = (theorem.source_json or {})["label_parse"]
    assert meta["number"] == "1.4"
    assert meta["kind"] == "theorem"
    assert meta["key"] == "theorem:1.4"
    assert meta["confidence"] == "high"


def test_ambiguous_ex_resolved_by_exercises_heading() -> None:
    md = "# Chapter 1\n\n## Exercises\n\nEx. 1.1 Prove something.\n"
    blocks = normalize_markdown(md, book_id="b1")
    ex = next(b for b in blocks if b.block_type is BlockType.EXERCISE and b.label == "Exercise 1.1")
    meta = (ex.source_json or {})["label_parse"]
    assert "ex_ambiguous" in meta["ambiguity"]
    assert meta["kind"] == "exercise"


def test_ambiguous_ex_without_heading_stays_paragraph() -> None:
    md = "# Chapter 1\n\nEx. 1.1 Something unclassified.\n"
    blocks = normalize_markdown(md, book_id="b1")
    para = blocks[-1]
    assert para.block_type is BlockType.PARAGRAPH
    meta = (para.source_json or {})["label_parse"]
    assert "ex_ambiguous" in meta["ambiguity"]
    assert meta["confidence"] == "low"


def test_ocr_like_label_low_confidence_metadata() -> None:
    md = "# Chapter 1\n\nThe0rem 1.1. Statement.\n"
    blocks = normalize_markdown(md, book_id="b1")
    theorem = next(b for b in blocks if b.block_type is BlockType.THEOREM)
    assert theorem.label == "Theorem 1.1"
    meta = (theorem.source_json or {})["label_parse"]
    assert meta["confidence"] == "low"
    assert "ocr_uncertain" in meta["ambiguity"]


def test_plain_paragraph_has_no_label_metadata() -> None:
    md = "# Chapter 1\n\nThis is a plain paragraph.\n"
    blocks = normalize_markdown(md, book_id="b1")
    para = blocks[-1]
    assert para.block_type is BlockType.PARAGRAPH
    assert para.raw_text is None
    assert "label_parse" not in (para.source_json or {})
