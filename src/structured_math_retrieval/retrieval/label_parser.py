"""定理族标签解析（规格 4.4 / 4.5）。

分层：字符规范化 → 别名表 → 最长合法点分编号 → 结构校验。

- Lemma1.1 / Lemma 1.1 / lemma 1.1. / 引理 1.1 → lemma:1.1
- Theorem 1.4 (Weyl) → number 取 1.4，绝不回退为 1
- Ex. 1.1 只返回歧义候选（example/exercise），可由小节标题消歧，不静默选择
- OCR 疑似混淆（I/l/1、O/0）只标记 low confidence，不静默修复
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from structured_math_retrieval.retrieval.normalization import normalize_label_text

Confidence = Literal["high", "medium", "low"]

# 别名 → canonical kind；存储已规范化（小写）的形式，匹配时按长度降序。
_ALIASES: dict[str, str] = {
    "lemma": "lemma",
    "lem": "lemma",
    "lem.": "lemma",
    "引理": "lemma",
    "theorem": "theorem",
    "thm": "theorem",
    "thm.": "theorem",
    "定理": "theorem",
    "definition": "definition",
    "def": "definition",
    "def.": "definition",
    "定义": "definition",
    "proposition": "proposition",
    "prop": "proposition",
    "prop.": "proposition",
    "命题": "proposition",
    "corollary": "corollary",
    "cor": "corollary",
    "cor.": "corollary",
    "推论": "corollary",
    "example": "example",
    "eg": "example",
    "eg.": "example",
    "例": "example",
    "例子": "example",
    "例题": "example",
    "remark": "remark",
    "rem": "remark",
    "rem.": "remark",
    "注": "remark",
    "注释": "remark",
    "备注": "remark",
    "exercise": "exercise",
    "exercises": "exercise",
    "problem": "exercise",
    "problems": "exercise",
    "习题": "exercise",
    "练习": "exercise",
}

# 需要结合块类型 / Exercises·Examples 小节标题消歧的别名。
_AMBIGUOUS_ALIASES: dict[str, tuple[str, ...]] = {
    "ex": ("example", "exercise"),
    "ex.": ("example", "exercise"),
}

_CANDIDATES = sorted(set(_ALIASES) | set(_AMBIGUOUS_ALIASES), key=len, reverse=True)

_ABBREVIATED_ALIASES = {"lem.", "thm.", "def.", "prop.", "cor.", "rem.", "eg."}
_PLURAL_ALIASES = {"exercises", "problems"}

# OCR 常见混淆类别：I/l/1 与 O/0 各自归为一类（仅用于别名匹配，不做修复）。
_OCR_CLASSES = str.maketrans({"i": "#", "l": "#", "1": "#", "o": "@", "0": "@"})

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)*")
_NUMBER_TRIM_RE = re.compile(r"\.\d+$")
_FUZZY_NUMBER_RE = re.compile(r"[0-9il]+(?:\.[0-9il]+)*", re.IGNORECASE)

# 编号之后的合法右边界；点/横线后跟数字表示编号片段，不算边界（避免部分回退）。
_BOUNDARY_PUNCT = set(".:：。—–-~)】」』]}>；;，,")
_OPENERS = set("([（【「『<")

_EXERCISE_HEADING_KEYS = ("exercise", "exercises", "problem", "problems", "习题", "练习")
_EXAMPLE_HEADING_KEYS = ("example", "examples", "例", "例子", "例题")


class LabelParseResult(BaseModel):
    """一次标签解析的结构化结果。

    kind/number/key 为规范化候选；confidence 为 high/medium/low；
    ambiguity 与 reasons 是稳定代码（如 "ex_ambiguous"、"ocr_uncertain"）。
    """

    raw: str
    normalized: str
    kind: str | None = None
    number: str | None = None
    key: str | None = None
    canonical_label: str | None = None
    aliases: list[str] = []
    confidence: Confidence | None = None
    ambiguity: list[str] = []
    reasons: list[str] = []
    candidates: list[str] = []


def _is_chinese(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def _match_alias(normalized: str) -> tuple[str | None, str, str | None, bool]:
    """返回 (alias, rest, kind, ocr_fuzzy)；精确匹配优先，其次 OCR 类别模糊匹配。"""
    for alias in _CANDIDATES:
        if normalized.startswith(alias):
            return alias, normalized[len(alias) :], _ALIASES.get(alias), False
    folded = normalized.translate(_OCR_CLASSES)
    for alias in _CANDIDATES:
        if folded.startswith(alias.translate(_OCR_CLASSES)):
            return alias, normalized[len(alias) :], _ALIASES.get(alias), True
    return None, normalized, None, False


def _is_legal_boundary(remainder: str) -> bool:
    if not remainder:
        return True
    if remainder[0].isspace():
        return True
    char = remainder[0]
    if char in _BOUNDARY_PUNCT:
        return not (len(remainder) > 1 and remainder[1].isdigit())
    return char in _OPENERS


def _extract_number(rest: str) -> tuple[str | None, str]:
    """最长合法点分编号；仅当整段编号越界时逐段回退，绝不截成更短编号。"""
    match = _NUMBER_RE.match(rest)
    if match is None:
        return None, rest
    number = match.group(0)
    remainder = rest[match.end() :]
    while True:
        if _is_legal_boundary(remainder):
            return number, remainder
        trimmed = _NUMBER_TRIM_RE.sub("", number)
        if trimmed == number:
            return None, rest
        removed = number[len(trimmed) :]
        number = trimmed
        remainder = removed + remainder


def _variant_reasons(raw: str) -> list[str]:
    reasons: list[str] = []
    if any(char.isupper() for char in raw):
        reasons.append("case_variant")
    if any("\uff01" <= char <= "\uffef" for char in raw):
        reasons.append("fullwidth")
    if any(char.isspace() and char not in " \t" for char in raw):
        reasons.append("unicode_space")
    return reasons


def _base_confidence(alias: str) -> Confidence:
    if alias in _ABBREVIATED_ALIASES:
        return "medium"
    if alias in _PLURAL_ALIASES:
        return "medium"
    return "high"


def _aliases_for_kind(kind: str) -> list[str]:
    return sorted(alias for alias, alias_kind in _ALIASES.items() if alias_kind == kind)


def _resolve_ex_ambiguity(alias: str, heading: str | None) -> str | None:
    if alias not in _AMBIGUOUS_ALIASES or heading is None:
        return None
    normalized = normalize_label_text(heading)
    if not normalized:
        return None
    if any(normalized == key or normalized.startswith(key) for key in _EXERCISE_HEADING_KEYS):
        return "exercise"
    if any(normalized == key or normalized.startswith(key) for key in _EXAMPLE_HEADING_KEYS):
        return "example"
    return None


def parse_label(text: str, *, heading: str | None = None) -> LabelParseResult:
    """解析块首标签；返回规范化 kind/number/key 与置信度、歧义/原因代码。

    heading 用于在 Ex. 歧义时按小节标题（Exercises/Examples）消歧。
    """
    raw = text
    normalized = normalize_label_text(text)
    result = LabelParseResult(raw=raw, normalized=normalized)
    if not normalized:
        result.reasons.append("empty")
        return result

    alias, rest, kind, ocr_fuzzy = _match_alias(normalized)
    if alias is None:
        result.reasons.append("unrecognized")
        return result

    result.reasons.append("alias_matched")
    result.reasons.extend(_variant_reasons(raw))
    if _is_chinese(alias):
        result.reasons.append("chinese_alias")
    if alias in _ABBREVIATED_ALIASES:
        result.reasons.append("abbreviation")
    elif alias in _PLURAL_ALIASES:
        result.reasons.append("plural_alias")
    if ocr_fuzzy:
        result.reasons.append("ocr_uncertain_alias")
        result.ambiguity.append("ocr_uncertain")
        result.confidence = "low"

    # 别名与编号之间允许空白（含窄空格/NBSP，已归一）以及可选冒号/点号。
    separator = re.match(r"[ :.]*", rest)
    assert separator is not None  # 空匹配，恒非 None
    number_rest = rest[separator.end() :]
    number, remainder = _extract_number(number_rest)
    if number is not None:
        result.number = number
        if remainder:
            first = remainder.lstrip()[:1]
            if first in _BOUNDARY_PUNCT:
                result.reasons.append("trailing_punct")
            elif first in _OPENERS:
                result.reasons.append("paren_title")
    else:
        if _NUMBER_RE.match(number_rest) is not None:
            result.reasons.append("invalid_number_boundary")
        if _FUZZY_NUMBER_RE.match(number_rest) is not None:
            result.reasons.append("ocr_uncertain_number")
            result.ambiguity.append("ocr_uncertain")
            result.confidence = "low"
        else:
            result.reasons.append("missing_number")
            if result.confidence is None:
                result.confidence = "low"

    if kind is None:
        candidates = list(_AMBIGUOUS_ALIASES.get(alias, ()))
        resolved = _resolve_ex_ambiguity(alias, heading)
        if resolved is not None:
            result.kind = resolved
            result.candidates = candidates
            result.ambiguity.append("ex_ambiguous")
            result.reasons.append("resolved_via_heading")
            result.confidence = "medium"
        else:
            result.candidates = candidates
            result.ambiguity.append("ex_ambiguous")
            result.reasons.append("ambiguous_alias")
            result.confidence = "low"
    else:
        result.kind = kind

    if result.kind is not None and number is not None:
        result.key = f"{result.kind}:{number}"
        result.canonical_label = f"{result.kind.capitalize()} {number}"
        result.aliases = _aliases_for_kind(result.kind)

    if result.confidence is None:
        result.confidence = _base_confidence(alias)
    return result
