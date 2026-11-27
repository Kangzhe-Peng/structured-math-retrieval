"""字符规范化（规格 4.4 第一层）。

分层：NFKC Unicode 规范化 → 窄空格/不间断空格归一 → PDF 连字还原 →
大小写折叠。标签解析与页码解析共用，避免各写一套。
"""

from __future__ import annotations

import re
import unicodedata

# PDF 提取常见的连字（ﬁ/fl/ﬀ/ﬃ/ﬄ/st）。
_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}

# re.\s 不覆盖的零宽/不可见字符。
_EXTRA_WS = {
    "\u200b",  # zero-width space
    "\ufeff",  # zero-width no-break space
}

_WS_RE = re.compile(r"\s+")


def de_ligature(text: str) -> str:
    """把 PDF 提取的连字（ﬁ/fl/ﬀ/ﬃ/ﬄ/st）还原为普通字母。"""
    for ligature, replacement in _LIGATURES.items():
        text = text.replace(ligature, replacement)
    return text


def collapse_whitespace(text: str) -> str:
    """把全部 Unicode 空白（含窄空格/不间断空格）归一为单个普通空格。"""
    chars: list[str] = []
    for char in text:
        if char in _EXTRA_WS:
            continue
        if char.isspace():
            chars.append(" ")
        else:
            chars.append(char)
    return _WS_RE.sub(" ", "".join(chars)).strip()


def normalize_label_text(text: str) -> str:
    """标签字符规范化：NFKC → 空白归一 → 连字还原 → 大小写折叠。"""
    text = unicodedata.normalize("NFKC", text)
    text = collapse_whitespace(text)
    text = de_ligature(text)
    return text.casefold()


_RANGE_DASHES = str.maketrans({"–": "-", "—": "-", "～": "-", "〜": "-"})


def normalize_page_text(text: str) -> str:
    """页码字符规范化：NFKC → 空白归一 → 连字还原 → 大小写折叠 → 范围横线归一。"""
    text = unicodedata.normalize("NFKC", text)
    text = collapse_whitespace(text)
    text = de_ligature(text)
    text = text.casefold()
    return text.translate(_RANGE_DASHES)
