"""Blocking, evidence-validated mathematical dictionary generation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, Field

from structured_math_retrieval.db.repositories.math_terms import (
    MathTermExtractionRunRepository,
    MathTermRepository,
    normalize_term,
)
from structured_math_retrieval.ingestion.structure import SectionSpec, clean_heading_title
from structured_math_retrieval.models.document import DocumentBlock
from structured_math_retrieval.providers.base import GenerateRequest, Provider

TERM_SCHEMA_VERSION = "v1.5.1"
_CHUNK_CHARACTERS = 20_000
_TERM_SUFFIX = r"(?:定理|引理|公式|导数|测度)"
_CHINESE_TERM = re.compile(rf"[\u4e00-\u9fff]{{2,10}}{_TERM_SUFFIX}")
_LATIN_TERM = re.compile(rf"[A-Za-z][A-Za-z\-–— ]{{0,48}}?{_TERM_SUFFIX}")
_NAMED_PAREN = re.compile(r"[（(]([^（）()]{2,80}(?:定理|引理|公式|导数|测度|Theorem|Lemma))[）)]")
_CALLED = re.compile(r"称.{0,14}?为.{0,5}?([A-Za-z\u4e00-\u9fff\-–— ]{2,30})[，。,.；;]")


class ExtractedMathTerm(BaseModel):
    canonical_term: str
    aliases_same_language: list[str] = Field(default_factory=list)
    term_type: str = "concept"
    definition_or_statement_block_id: str | None = None
    evidence_block_ids: list[str] = Field(default_factory=list)
    evidence_quote: str
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class TermExtractionOutput(BaseModel):
    terms: list[ExtractedMathTerm] = Field(default_factory=list)


class TermDictionaryBuildError(RuntimeError):
    pass


class TermDictionaryBuildResult(BaseModel):
    terms: int
    sections_total: int
    sections_completed: int
    sections_failed: int
    failed_sections: list[str] = Field(default_factory=list)


ProgressCallback = Callable[[int, int, str | None], Awaitable[None]]


class MathTermDictionaryBuilder:
    def __init__(
        self,
        *,
        terms: MathTermRepository,
        runs: MathTermExtractionRunRepository,
        primary_provider: Provider | None = None,
        fallback_provider: Provider | None = None,
        primary_thinking: str = "enabled",
    ) -> None:
        self._terms = terms
        self._runs = runs
        self._primary = primary_provider
        self._fallback = fallback_provider
        self._primary_thinking = primary_thinking

    async def build(
        self,
        *,
        book_id: str,
        sections: list[SectionSpec],
        blocks: list[DocumentBlock],
        progress: ProgressCallback | None = None,
        force: bool = False,
    ) -> TermDictionaryBuildResult:
        section_packets = [(section, _blocks_for_section(section, blocks)) for section in sections]
        all_terms: list[dict[str, Any]] = []
        failed: list[str] = []
        completed = 0
        for section, section_blocks in section_packets:
            packet_hash = _input_hash(section, section_blocks)
            cached = (
                None
                if force
                else await self._runs.get_success(
                    book_id=book_id,
                    section_id=section.section_id,
                    input_hash=packet_hash,
                    schema_version=TERM_SCHEMA_VERSION,
                )
            )
            if cached is not None:
                section_terms = list(cached.result_json.get("terms", []))
            else:
                try:
                    section_terms = await self._extract_section(
                        book_id=book_id,
                        section=section,
                        blocks=section_blocks,
                        input_hash=packet_hash,
                    )
                except Exception as exc:
                    failed.append(section.section_id)
                    await self._runs.record(
                        book_id=book_id,
                        section_id=section.section_id,
                        input_hash=packet_hash,
                        model=self._fallback.model_name if self._fallback else "deterministic",
                        thinking="enabled" if self._fallback else "none",
                        schema_version=TERM_SCHEMA_VERSION,
                        status="failed",
                        error=str(exc),
                    )
                    if progress is not None:
                        await progress(completed, len(sections), section.section_id)
                    continue
            all_terms.extend(section_terms)
            completed += 1
            if progress is not None:
                await progress(completed, len(sections), None)

        if failed:
            raise TermDictionaryBuildError("术语词典生成失败的小节：" + ", ".join(failed))
        count = await self._terms.replace_for_book(book_id, all_terms)
        return TermDictionaryBuildResult(
            terms=count,
            sections_total=len(sections),
            sections_completed=completed,
            sections_failed=0,
        )

    async def _extract_section(
        self,
        *,
        book_id: str,
        section: SectionSpec,
        blocks: list[DocumentBlock],
        input_hash: str,
    ) -> list[dict[str, Any]]:
        deterministic = _deterministic_terms(section, blocks)
        if self._primary is None:
            result = deterministic
            await self._record_success(book_id, section, input_hash, "deterministic", "none", result)
            return result

        primary_error: Exception | None = None
        try:
            model_terms = await _call_extractor(self._primary, section, blocks)
            validated = _validate_model_terms(section, blocks, model_terms)
            if _named_recall(deterministic, validated) < 0.9:
                raise TermDictionaryBuildError("Flash 显式术语召回率低于 90%")
            result = _merge_terms(deterministic, validated)
            await self._record_success(
                book_id,
                section,
                input_hash,
                self._primary.model_name,
                self._primary_thinking,
                result,
            )
            return result
        except Exception as exc:
            primary_error = exc
            await self._runs.record(
                book_id=book_id,
                section_id=section.section_id,
                input_hash=input_hash,
                model=self._primary.model_name,
                thinking=self._primary_thinking,
                schema_version=TERM_SCHEMA_VERSION,
                status="failed",
                error=str(exc),
            )

        if self._fallback is None:
            raise TermDictionaryBuildError(str(primary_error)) from primary_error
        fallback_terms = await _call_extractor(self._fallback, section, blocks)
        validated = _validate_model_terms(section, blocks, fallback_terms)
        if _named_recall(deterministic, validated) < 0.9:
            raise TermDictionaryBuildError("utility 模型显式术语召回率低于 90%")
        result = _merge_terms(deterministic, validated)
        await self._record_success(book_id, section, input_hash, self._fallback.model_name, "enabled", result)
        return result

    async def _record_success(
        self,
        book_id: str,
        section: SectionSpec,
        input_hash: str,
        model: str,
        thinking: str,
        terms: list[dict[str, Any]],
    ) -> None:
        await self._runs.record(
            book_id=book_id,
            section_id=section.section_id,
            input_hash=input_hash,
            model=model,
            thinking=thinking,
            schema_version=TERM_SCHEMA_VERSION,
            status="completed",
            result_json={"terms": terms},
        )


def _blocks_for_section(section: SectionSpec, blocks: list[DocumentBlock]) -> list[DocumentBlock]:
    title = normalize_term(section.title)
    matched = [
        block
        for block in blocks
        if section.start_page <= block.page_start <= section.end_page
        and (
            any(title and title in normalize_term(heading) for heading in block.heading_path)
            or (block.block_type.value == "heading" and title in normalize_term(block.text))
        )
    ]
    if matched:
        return sorted(matched, key=lambda block: block.order_index)
    return sorted(
        [block for block in blocks if section.start_page <= block.page_start <= section.end_page],
        key=lambda block: block.order_index,
    )


def _deterministic_terms(section: SectionSpec, blocks: list[DocumentBlock]) -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    heading_block = next((block for block in blocks if block.block_type.value == "heading"), None)
    if section.title.strip() and heading_block is not None:
        _add_term(found, section.title, section, heading_block, section.title, "section_title")
    for block in blocks:
        if block.block_type.value == "heading":
            heading_term = clean_heading_title(block.text)
            if heading_term and heading_term in block.text:
                _add_term(found, heading_term, section, block, heading_term, "section_title")
        candidates: list[str] = []
        candidates.extend(_CHINESE_TERM.findall(block.text))
        candidates.extend(value.strip() for value in _LATIN_TERM.findall(block.text))
        candidates.extend(value.strip() for value in _NAMED_PAREN.findall(block.text))
        candidates.extend(value.strip() for value in _CALLED.findall(block.text))
        for candidate in candidates:
            candidate = candidate.strip(" ，。:：；;()（）")
            normalized = normalize_term(candidate)
            if 2 <= len(normalized) <= 32 and candidate in block.text:
                _add_term(found, candidate, section, block, candidate, "deterministic")

    joined = " ".join(block.text for block in blocks)
    local_headings = " ".join([section.title, *(block.text for block in blocks if block.block_type.value == "heading")])
    if "极坐标" in local_headings and re.search(r"S\s*n?[−\-]?1", joined) and "测度" in joined:
        evidence = next(
            (block for block in blocks if "测度" in block.text and re.search(r"S\s*n?[−\-]?1", block.text)),
            heading_block,
        )
        if evidence is not None:
            quote = "测度" if "测度" in evidence.text else section.title
            _add_term(found, "球面测度", section, evidence, quote, "deterministic_inference", confidence=0.9)
    return list(found.values())


def _add_term(
    found: dict[str, dict[str, Any]],
    term: str,
    section: SectionSpec,
    block: DocumentBlock,
    evidence_quote: str,
    source: str,
    *,
    confidence: float = 1.0,
) -> None:
    normalized = normalize_term(term)
    if normalized in found:
        return
    aliases = sorted({term.replace(" ", ""), term.replace("–", "-").replace("—", "-")} - {term})
    found[normalized] = {
        "canonical_term": term,
        "aliases": aliases,
        "term_type": _term_type(term),
        "definition_block_id": (
            block.id if block.block_type.value in {"definition", "theorem", "lemma", "proposition"} else None
        ),
        "section_ids": [section.section_id],
        "evidence_block_ids": [block.id],
        "confidence": confidence,
        "source": source,
    }


async def _call_extractor(
    provider: Provider, section: SectionSpec, blocks: list[DocumentBlock]
) -> list[ExtractedMathTerm]:
    collected: list[ExtractedMathTerm] = []
    for chunk in _section_chunks(blocks):
        payload = [
            {
                "block_id": block.id,
                "type": block.block_type.value,
                "label": block.label,
                "text": block.text,
            }
            for block in chunk
        ]
        result = await provider.generate(
            GenerateRequest(
                system_prompt=(
                    "你是教材数学术语抽取器。只抽取输入小节中有逐字证据的数学术语、同语言别名和对象关系。"
                    "不得翻译术语，不得补充教材外知识。evidence_quote 必须是对应教材块中的连续原文；"
                    "所有 block_id 必须原样来自输入。返回给定结构化输出。"
                ),
                user_prompt=json.dumps(
                    {"section_id": section.section_id, "section_title": section.title, "blocks": payload},
                    ensure_ascii=False,
                ),
                output_model=TermExtractionOutput,
                temperature=0.0,
                purpose="textbook_term_extraction",
            )
        )
        parsed = result.parsed
        if not isinstance(parsed, TermExtractionOutput):
            raise TermDictionaryBuildError("术语抽取模型未返回结构化结果")
        collected.extend(parsed.terms)
    return collected


def _section_chunks(blocks: list[DocumentBlock]) -> list[list[DocumentBlock]]:
    chunks: list[list[DocumentBlock]] = []
    current: list[DocumentBlock] = []
    size = 0
    for block in blocks:
        if current and size + len(block.text) > _CHUNK_CHARACTERS:
            chunks.append(current)
            current = current[-1:]
            size = sum(len(item.text) for item in current)
        current.append(block)
        size += len(block.text)
    if current:
        chunks.append(current)
    return chunks or [[]]


def _validate_model_terms(
    section: SectionSpec, blocks: list[DocumentBlock], terms: list[ExtractedMathTerm]
) -> list[dict[str, Any]]:
    by_id = {block.id: block for block in blocks}
    validated: list[dict[str, Any]] = []
    for term in terms:
        evidence_ids = list(dict.fromkeys(term.evidence_block_ids))
        quote = _normalize_evidence(term.evidence_quote)
        if not evidence_ids and quote:
            inferred_ids = [block_id for block_id, block in by_id.items() if quote in _normalize_evidence(block.text)]
            if len(inferred_ids) == 1:
                evidence_ids = inferred_ids
        if not evidence_ids or any(block_id not in by_id for block_id in evidence_ids):
            continue
        if not quote or not any(quote in _normalize_evidence(by_id[block_id].text) for block_id in evidence_ids):
            continue
        definition_id = term.definition_or_statement_block_id
        if definition_id is not None and definition_id not in by_id:
            continue
        if definition_id is None and len(evidence_ids) == 1:
            evidence_block = by_id[evidence_ids[0]]
            if evidence_block.block_type.value in {"definition", "theorem", "lemma", "proposition"}:
                definition_id = evidence_block.id
        validated.append(
            {
                "canonical_term": term.canonical_term.strip(),
                "aliases": [alias.strip() for alias in term.aliases_same_language if alias.strip()],
                "term_type": term.term_type,
                "definition_block_id": definition_id,
                "section_ids": [section.section_id],
                "evidence_block_ids": evidence_ids,
                "confidence": term.confidence,
                "source": "model",
            }
        )
    return validated


def _merge_terms(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for item in (term for group in groups for term in group):
        key = normalize_term(str(item["canonical_term"]))
        current = merged.get(key)
        if current is None:
            merged[key] = dict(item)
            continue
        current["aliases"] = sorted(set(current.get("aliases", [])) | set(item.get("aliases", [])))
        current["evidence_block_ids"] = sorted(
            set(current.get("evidence_block_ids", [])) | set(item.get("evidence_block_ids", []))
        )
        current["source"] = "model" if item.get("source") == "model" else current.get("source")
    return list(merged.values())


def _named_recall(deterministic: list[dict[str, Any]], model: list[dict[str, Any]]) -> float:
    required = {
        normalize_term(str(term["canonical_term"])) for term in deterministic if term.get("source") == "deterministic"
    }
    if not required:
        return 1.0
    candidates = {
        normalize_term(value)
        for term in model
        for value in [str(term["canonical_term"]), *map(str, term.get("aliases", []))]
    }
    return len(required & candidates) / len(required)


def _input_hash(section: SectionSpec, blocks: list[DocumentBlock]) -> str:
    digest = hashlib.sha256()
    digest.update(TERM_SCHEMA_VERSION.encode())
    digest.update(section.title.encode("utf-8"))
    for block in blocks:
        digest.update(block.id.encode("utf-8"))
        digest.update(block.text.encode("utf-8"))
    return digest.hexdigest()


def _normalize_evidence(value: str) -> str:
    return "".join(value.split())


def _term_type(term: str) -> str:
    for suffix, kind in (
        ("定理", "theorem"),
        ("引理", "lemma"),
        ("公式", "formula"),
        ("导数", "derivative"),
        ("测度", "measure"),
        ("积分", "integral"),
        ("函数", "function"),
        ("空间", "space"),
    ):
        if term.endswith(suffix):
            return kind
    return "concept"
