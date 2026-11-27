"""Contracts and validation for evidence-authored retrieval evaluation cases."""

from __future__ import annotations

import math
import re
from collections import Counter
from difflib import SequenceMatcher
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class EvaluationQueryStyle(StrEnum):
    CONTENT_DESCRIPTION = "content_description"
    KEYWORD_TOPIC = "keyword_topic"
    MULTI_KEYWORD_DISAMBIGUATION = "multi_keyword_disambiguation"


class AuthoredQuestion(BaseModel):
    target_object_id: str
    user_message: str
    target_keywords: list[str] = Field(default_factory=list)
    distractor_keywords: list[str] = Field(default_factory=list)
    banned_anchor_terms: list[str] = Field(default_factory=list)
    authoring_notes: str

    @model_validator(mode="after")
    def normalize_terms(self) -> AuthoredQuestion:
        self.target_keywords = _unique_terms(self.target_keywords)
        self.distractor_keywords = _unique_terms(self.distractor_keywords)
        self.banned_anchor_terms = _unique_terms(self.banned_anchor_terms)
        self.user_message = " ".join(self.user_message.split())
        return self


class AuthoredQuestionBatch(BaseModel):
    questions: list[AuthoredQuestion]


_EXACT_LABEL = re.compile(
    r"(?:Theorem|Lemma|Definition|Example|Exercise|Corollary|Proposition|"
    r"定理|引理|定义|例题|例子|例|习题|练习|命题|推论)\s*\d",
    re.IGNORECASE,
)
_STRUCTURE_ANCHOR = re.compile(
    r"(?:第\s*\d+\s*(?:章|节|页)|(?:chapter|section|page)\s*\d+)",
    re.IGNORECASE,
)
_HAN = re.compile(r"[\u4e00-\u9fff]")


def validate_authored_cases(
    cases: list[dict[str, Any]],
    *,
    expected_styles: dict[str, int],
    valid_object_ids: set[str],
    valid_block_ids: set[str],
) -> list[str]:
    errors: list[str] = []
    styles = Counter(str(case["query_style"]) for case in cases)
    if dict(styles) != expected_styles:
        errors.append(f"query style counts mismatch: {dict(styles)} != {expected_styles}")
    ordinals = [int(case["ordinal"]) for case in cases]
    if ordinals != list(range(1, len(cases) + 1)):
        errors.append("ordinals must be contiguous and start at one")

    normalized_messages: list[tuple[int, str]] = []
    for case in cases:
        ordinal = int(case["ordinal"])
        message = str(case["user_message"]).strip()
        normalized = _normalize(message)
        normalized_messages.append((ordinal, normalized))
        if len(_HAN.findall(message)) < 8:
            errors.append(f"case {ordinal}: query is not a substantive Chinese question")
        if _EXACT_LABEL.search(message):
            errors.append(f"case {ordinal}: exact label leaked")
        if _STRUCTURE_ANCHOR.search(message):
            errors.append(f"case {ordinal}: chapter/section/page anchor leaked")
        for term in case["banned_anchor_terms"]:
            if len(_normalize(str(term))) >= 2 and _normalize(str(term)) in normalized:
                errors.append(f"case {ordinal}: banned anchor leaked: {term}")

        primary = set(case["expected_primary_object_ids"])
        acceptable = set(case["acceptable_object_ids"])
        forbidden = set(case["forbidden_object_ids"])
        dependencies = set(case["expected_dependency_ids"])
        referenced = primary | acceptable | forbidden | dependencies
        if not primary or not primary <= valid_object_ids:
            errors.append(f"case {ordinal}: primary object is missing or invalid")
        if referenced - valid_object_ids:
            errors.append(f"case {ordinal}: references objects outside the book")
        if primary & acceptable or primary & forbidden or acceptable & forbidden:
            errors.append(f"case {ordinal}: object roles overlap")
        if set(case["evidence_block_ids"]) - valid_block_ids or not case["evidence_block_ids"]:
            errors.append(f"case {ordinal}: evidence blocks are missing or invalid")

        style = str(case["query_style"])
        targets = [str(value) for value in case["target_keywords"]]
        distractors = [str(value) for value in case["distractor_keywords"]]
        if style == EvaluationQueryStyle.CONTENT_DESCRIPTION.value:
            if not case["banned_anchor_terms"]:
                errors.append(f"case {ordinal}: content description has no banned anchors")
        elif style == EvaluationQueryStyle.KEYWORD_TOPIC.value:
            if not 1 <= len(targets) <= 2:
                errors.append(f"case {ordinal}: keyword topic must contain one or two keywords")
            if any(_normalize(term) not in normalized for term in targets):
                errors.append(f"case {ordinal}: target keyword is absent from query")
        elif style == EvaluationQueryStyle.MULTI_KEYWORD_DISAMBIGUATION.value:
            if not 3 <= len(targets) + len(distractors) <= 5:
                errors.append(f"case {ordinal}: multi-keyword query must contain three to five keywords")
            if not distractors or not forbidden:
                errors.append(f"case {ordinal}: multi-keyword query lacks real confusers")
            if any(_normalize(term) not in normalized for term in [*targets, *distractors]):
                errors.append(f"case {ordinal}: declared keyword is absent from query")

    for index, (left_ordinal, left) in enumerate(normalized_messages):
        for right_ordinal, right in normalized_messages[index + 1 :]:
            if left == right or SequenceMatcher(None, left, right).ratio() >= 0.88:
                errors.append(f"cases {left_ordinal}/{right_ordinal}: duplicate or near-duplicate queries")
    return errors


def validate_dataset_distribution(
    cases: list[dict[str, Any]],
    *,
    object_types: dict[str, str],
    object_chapters: dict[str, str],
    min_chapters: int,
) -> list[str]:
    errors: list[str] = []
    section_counts: Counter[str] = Counter()
    chapters: set[str] = set()
    by_style: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        style = str(case["query_style"])
        by_style.setdefault(style, []).append(case)
        section_counts.update(str(value) for value in case["expected_section_ids"])
        primary_ids = list(case["expected_primary_object_ids"])
        if primary_ids and primary_ids[0] in object_chapters:
            chapters.add(object_chapters[primary_ids[0]])
    if max(section_counts.values(), default=0) > 2:
        errors.append("more than two cases selected from the same section")
    if len(chapters) < min_chapters:
        errors.append(f"chapter coverage is {len(chapters)}, expected at least {min_chapters}")
    for style, style_cases in by_style.items():
        examples = sum(
            object_types.get(str(case["expected_primary_object_ids"][0])) == "example"
            for case in style_cases
            if case["expected_primary_object_ids"]
        )
        minimum = math.ceil(len(style_cases) / 3)
        if examples < minimum:
            errors.append(f"{style}: example count {examples} is below {minimum}")
    return errors


def _unique_terms(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value.strip() for value in values if value.strip()))


def _normalize(value: str) -> str:
    return "".join(value.casefold().split())
