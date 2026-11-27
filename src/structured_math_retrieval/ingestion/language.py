"""Deterministic textbook-language sampling performed during import."""

from __future__ import annotations

from pydantic import BaseModel

from structured_math_retrieval.models.document import DocumentBlock

LANGUAGE_SAMPLE_VERSION = "v1-stratified-20"
_BUCKETS = 20


class LanguageDetection(BaseModel):
    language: str
    confidence: float
    han_count: int
    latin_count: int
    sampled_characters: int
    sample_version: str = LANGUAGE_SAMPLE_VERSION


def detect_textbook_language(blocks: list[DocumentBlock], *, max_characters: int = 50_000) -> LanguageDetection:
    """Sample Han/Latin characters evenly across ordered textbook blocks."""

    if max_characters < 1:
        raise ValueError("max_characters must be positive")
    ordered = sorted(blocks, key=lambda block: block.order_index)
    buckets: list[list[str]] = [[] for _ in range(_BUCKETS)]
    total_blocks = max(1, len(ordered))
    for index, block in enumerate(ordered):
        bucket = min(_BUCKETS - 1, index * _BUCKETS // total_blocks)
        buckets[bucket].extend(_eligible_characters(block.text))

    sampled: list[str] = []
    active = [(chars, 0) for chars in buckets if chars]
    remaining = max_characters
    while active and remaining > 0:
        share = max(1, remaining // len(active))
        next_active: list[tuple[list[str], int]] = []
        for chars, offset in active:
            take = min(share, len(chars) - offset, remaining)
            sampled.extend(chars[offset : offset + take])
            offset += take
            remaining -= take
            if offset < len(chars):
                next_active.append((chars, offset))
            if remaining == 0:
                break
        active = next_active

    han = sum(_is_han(char) for char in sampled)
    latin = sum(_is_latin(char) for char in sampled)
    total = han + latin
    if total < 1_000:
        language = "unknown"
        confidence = 0.0 if total == 0 else max(han, latin) / total
    else:
        han_ratio = han / total
        latin_ratio = latin / total
        if han_ratio >= 0.6:
            language, confidence = "zh", han_ratio
        elif latin_ratio >= 0.6:
            language, confidence = "en", latin_ratio
        else:
            language, confidence = "mixed", max(han_ratio, latin_ratio)
    return LanguageDetection(
        language=language,
        confidence=round(confidence, 6),
        han_count=han,
        latin_count=latin,
        sampled_characters=total,
    )


def _eligible_characters(text: str) -> list[str]:
    return [char for char in text if _is_han(char) or _is_latin(char)]


def _is_han(char: str) -> bool:
    code = ord(char)
    return 0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF


def _is_latin(char: str) -> bool:
    code = ord(char)
    return 0x0041 <= code <= 0x005A or 0x0061 <= code <= 0x007A
