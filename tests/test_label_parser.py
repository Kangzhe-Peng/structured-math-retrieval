"""标签解析器（规格 4.4 / 4.5）单元测试。"""

from __future__ import annotations

from structured_math_retrieval.retrieval.label_parser import LabelParseResult, parse_label
from structured_math_retrieval.retrieval.normalization import collapse_whitespace, normalize_label_text


def test_canonical_english_labels() -> None:
    cases = {
        "Lemma 1.1": ("lemma", "1.1", "lemma:1.1", "Lemma 1.1"),
        "Theorem 1.4": ("theorem", "1.4", "theorem:1.4", "Theorem 1.4"),
        "Definition 2.3": ("definition", "2.3", "definition:2.3", "Definition 2.3"),
        "Proposition 3.1": ("proposition", "3.1", "proposition:3.1", "Proposition 3.1"),
        "Corollary 1.2": ("corollary", "1.2", "corollary:1.2", "Corollary 1.2"),
        "Example 1.1": ("example", "1.1", "example:1.1", "Example 1.1"),
        "Remark 1.1": ("remark", "1.1", "remark:1.1", "Remark 1.1"),
        "Exercise 34": ("exercise", "34", "exercise:34", "Exercise 34"),
        "Problem 3.2": ("exercise", "3.2", "exercise:3.2", "Exercise 3.2"),
    }
    for raw, expected in cases.items():
        result = parse_label(raw)
        assert (result.kind, result.number, result.key, result.canonical_label) == expected, raw
        assert result.confidence == "high", raw
        assert result.raw == raw
        assert result.aliases


def test_compact_and_spacing_variants() -> None:
    variants = [
        "Lemma1.1",
        "Lemma 1.1",
        "lemma 1.1",
        "lemma 1.1.",
        "LEMMA 1.1",
        "Lemma\u00a01.1",
        "Lemma\u202f1.1",
        "Lemma\u20091.1",
    ]
    for raw in variants:
        result = parse_label(raw)
        assert result.kind == "lemma", raw
        assert result.number == "1.1", raw
        assert result.key == "lemma:1.1", raw


def test_fullwidth_and_unicode_space() -> None:
    result = parse_label("Ｌｅｍｍａ\u3000１．１")
    assert result.kind == "lemma"
    assert result.number == "1.1"
    assert "fullwidth" in result.reasons

    assert normalize_label_text("Lemma\u202f1.1\u00a0x") == "lemma 1.1 x"
    assert collapse_whitespace("a\u200bb") == "ab"


def test_chinese_aliases() -> None:
    cases = [
        ("引理 1.1", "lemma", "1.1"),
        ("引理1.1", "lemma", "1.1"),
        ("定理 1.4", "theorem", "1.4"),
        ("定义 1.1", "definition", "1.1"),
        ("命题 2.1", "proposition", "2.1"),
        ("推论 1.2", "corollary", "1.2"),
        ("例 1.1", "example", "1.1"),
        ("例子 1.1", "example", "1.1"),
        ("例题 1.1", "example", "1.1"),
        ("习题 1.2", "exercise", "1.2"),
        ("练习 1.1", "exercise", "1.1"),
        ("引理 1.1。", "lemma", "1.1"),
    ]
    for raw, kind, number in cases:
        result = parse_label(raw)
        assert result.kind == kind, raw
        assert result.number == number, raw
        assert "chinese_alias" in result.reasons, raw


def test_abbreviations() -> None:
    cases = [
        ("Lem. 1.1", "lemma"),
        ("Thm. 1.4", "theorem"),
        ("Def. 1.1", "definition"),
        ("Prop. 2.1", "proposition"),
        ("Cor. 1.2", "corollary"),
        ("Rem. 1.1", "remark"),
        ("Eg. 1.1", "example"),
    ]
    for raw, kind in cases:
        result = parse_label(raw)
        assert result.kind == kind, raw
        assert "abbreviation" in result.reasons, raw
        assert result.confidence == "medium", raw


def test_theorem_1_4_weyl_never_backtracks() -> None:
    result = parse_label("Theorem 1.4 (Weyl)")
    assert result.kind == "theorem"
    assert result.number == "1.4"
    assert result.key == "theorem:1.4"
    assert result.canonical_label == "Theorem 1.4"
    assert "paren_title" in result.reasons

    assert parse_label("Theorem 1.4. (Weyl)").number == "1.4"
    assert parse_label("Theorem 1.4.").number == "1.4"
    assert parse_label("Theorem 1.4").number == "1.4"


def test_longest_dotted_number() -> None:
    assert parse_label("Exercise 1.2.1").number == "1.2.1"
    assert parse_label("Lemma 1.1.2").number == "1.1.2"
    assert parse_label("Theorem 10.4").number == "10.4"


def test_no_partial_backtracking_on_invalid_tail() -> None:
    result = parse_label("Lemma 1.4abc")
    assert result.kind == "lemma"
    assert result.number is None
    assert result.canonical_label is None
    assert "invalid_number_boundary" in result.reasons


def test_ex_ambiguity_returns_candidates() -> None:
    result = parse_label("Ex. 1.1")
    assert result.kind is None
    assert result.number == "1.1"
    assert "ex_ambiguous" in result.ambiguity
    assert result.candidates == ["example", "exercise"]
    assert result.confidence == "low"

    resolved = parse_label("Ex. 1.1", heading="Exercises")
    assert resolved.kind == "exercise"
    assert resolved.number == "1.1"
    assert "ex_ambiguous" in resolved.ambiguity
    assert "resolved_via_heading" in resolved.reasons

    resolved_example = parse_label("Ex. 1.1", heading="Examples")
    assert resolved_example.kind == "example"
    assert resolved_example.number == "1.1"


def test_ocr_like_aliases_flagged_not_repaired() -> None:
    result = parse_label("The0rem 1.4")
    assert result.kind == "theorem"
    assert result.number == "1.4"
    assert result.confidence == "low"
    assert "ocr_uncertain" in result.ambiguity
    assert "ocr_uncertain_alias" in result.reasons

    result2 = parse_label("Lemma l.l")
    assert result2.kind == "lemma"
    assert result2.number is None
    assert result2.confidence == "low"
    assert "ocr_uncertain" in result2.ambiguity
    assert "ocr_uncertain_number" in result2.reasons


def test_unrecognized_input() -> None:
    for raw in ["Hello world", "Chapter 4", "§4", "1.1", "The quick brown fox"]:
        result = parse_label(raw)
        assert result.kind is None, raw
        assert result.number is None, raw
        assert result.confidence is None, raw


def test_parse_result_is_pydantic_serializable() -> None:
    result = parse_label("Theorem 1.4 (Weyl)")
    data = result.model_dump()
    assert data["number"] == "1.4"
    assert isinstance(LabelParseResult(**data), LabelParseResult)
