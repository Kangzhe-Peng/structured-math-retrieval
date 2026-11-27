"""教材导入与定位服务（规格 6，Phase 2）。



流程：保存 PDF + SHA-256 → 检查重复 → 解析（适配器）→ 规范化 →

章节/小节索引 → 人工修正（重新解析不覆盖）→ 落库 → FTS5 → 结构审查报告。

"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pymupdf as fitz
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from structured_math_retrieval.config import Settings
from structured_math_retrieval.db.repositories.books import BookRepository
from structured_math_retrieval.db.repositories.chapters import ChapterRepository, SectionRepository
from structured_math_retrieval.db.repositories.corrections import StructureCorrectionRepository
from structured_math_retrieval.db.repositories.document_blocks import DocumentBlockRepository
from structured_math_retrieval.db.repositories.math_terms import MathTermExtractionRunRepository, MathTermRepository
from structured_math_retrieval.db.repositories.parse_manifests import ParseManifestRepository
from structured_math_retrieval.db.repositories.search import FtsRepository, SearchHit
from structured_math_retrieval.db.repositories.textbook_v2 import (
    IndexManifestRepository,
    TermQualityReportRepository,
    TextbookObjectRepository,
    TextbookRelationRepository,
)
from structured_math_retrieval.db.schema import Book, Chapter, Section
from structured_math_retrieval.ingestion.base import ParsedDirectoryAdapter, ParsedDocument, ParserAdapter
from structured_math_retrieval.ingestion.corrections import (
    apply_chapter_overrides,
    apply_corrections,
    load_corrections,
    parse_corrections,
    save_corrections,
)
from structured_math_retrieval.ingestion.errors import IngestionError
from structured_math_retrieval.ingestion.language import detect_textbook_language
from structured_math_retrieval.ingestion.mineru_adapter import MinerUAdapter
from structured_math_retrieval.ingestion.pdf_text_adapter import PdfTextAdapter
from structured_math_retrieval.ingestion.structure import (
    ChapterSpec,
    SectionSpec,
    StructureReviewReport,
    build_chapter_sections,
    build_review_report,
    extract_labels,
)
from structured_math_retrieval.ingestion.term_dictionary import (
    MathTermDictionaryBuilder,
    TermDictionaryBuildError,
    TermDictionaryBuildResult,
)
from structured_math_retrieval.models.document import DocumentBlock
from structured_math_retrieval.providers.base import Provider
from structured_math_retrieval.retrieval.label_parser import parse_label
from structured_math_retrieval.textbook_search.object_registry import TextbookObjectRegistryService
from structured_math_retrieval.textbook_search.relations import TextbookRelationService

logger = logging.getLogger(__name__)


class ImportResult(BaseModel):
    book_id: str

    title: str

    sha256: str

    status: str

    chapters: int = 0

    sections: int = 0

    blocks: int = 0

    duplicate: bool = False

    report: StructureReviewReport | None = None

    embedding_status: str = "not_requested"

    embedding_chunks: int = 0

    embedding_error: str | None = None

    language: str = "unknown"

    language_confidence: float = 0.0

    dictionary_terms: int = 0

    dictionary_sections_completed: int = 0

    dictionary_sections_total: int = 0

    object_count: int = 0

    relation_count: int = 0

    term_quality_status: str = "unassessed"


class PdfPreflightReport(BaseModel):
    file_name: str

    suggested_title: str

    sha256: str

    file_size: int

    page_count: int

    text_pages: int

    text_coverage: float

    chapters: int

    sections: int

    blocks: int

    labels: int

    counts_by_type: dict[str, int] = {}

    duplicate_book_id: str | None = None

    duplicate_title: str | None = None

    warnings: list[str] = []


class LocateResult(BaseModel):
    kind: str

    blocks: list[DocumentBlock] = []

    count: int = 0

    confidence: str | None = None

    ambiguity: list[str] = []

    reason_codes: list[str] = []

    raw_reference: str | None = None


class BookService:
    def __init__(
        self,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        adapter: ParserAdapter | None = None,
        term_primary_provider: Provider | None = None,
        term_fallback_provider: Provider | None = None,
    ) -> None:

        self._settings = settings

        self._session_factory = session_factory

        self._adapter = adapter

        self._books = BookRepository(session_factory)

        self._chapters = ChapterRepository(session_factory)

        self._sections = SectionRepository(session_factory)

        self._blocks = DocumentBlockRepository(session_factory)

        self._corrections = StructureCorrectionRepository(session_factory)

        self._fts = FtsRepository(session_factory)

        self._term_runs = MathTermExtractionRunRepository(session_factory)

        self._terms = MathTermRepository(session_factory)

        self._objects = TextbookObjectRepository(session_factory)

        self._relations = TextbookRelationRepository(session_factory)

        self._manifests = IndexManifestRepository(session_factory)

        self._parse_manifests = ParseManifestRepository(session_factory)

        self._object_registry = TextbookObjectRegistryService(
            objects=self._objects,
            terms=self._terms,
            quality_reports=TermQualityReportRepository(session_factory),
            books=self._books,
            parser_version=settings.textbook_object_parser_version,
        )

        self._relation_builder = TextbookRelationService(
            objects=self._objects,
            relations=self._relations,
        )

        self._term_builder = MathTermDictionaryBuilder(
            terms=self._terms,
            runs=self._term_runs,
            primary_provider=term_primary_provider,
            fallback_provider=term_fallback_provider,
            primary_thinking=settings.llm_term_extractor_thinking,
        )

    # ---- 导入 ----

    async def preflight_pdf(self, pdf_path: Path) -> PdfPreflightReport:
        """Inspect a PDF with the production adapter without writing application state."""

        pdf_path = Path(pdf_path)

        if not pdf_path.is_file():
            raise IngestionError(f"PDF 不存在: {pdf_path}")

        sha256 = _sha256(pdf_path)

        existing = await self._books.get_by_sha256(sha256)

        try:
            document = fitz.open(str(pdf_path))

        except Exception as exc:
            raise IngestionError(f"无法打开 PDF: {exc}") from exc

        try:
            if document.page_count < 1:
                raise IngestionError("PDF 没有可读取页面")

            text_pages = sum(
                bool(document.load_page(index).get_text("text").strip()) for index in range(document.page_count)
            )

            metadata = document.metadata or {}

            metadata_title = str(metadata.get("title") or "").strip()

            suggested_title = metadata_title.removesuffix(".pdf").strip() or pdf_path.stem

            page_count = document.page_count

        finally:
            document.close()

        adapter = self._production_adapter(language="ch" if _pdf_looks_chinese(pdf_path) else "en")

        parsed = await adapter.parse_pdf(pdf_path, work_dir=self._settings.parsed_dir / "preflight")

        blocks = extract_labels(parsed.blocks)

        chapters, sections = build_chapter_sections(blocks, book_id="preflight")

        coverage = text_pages / page_count

        warnings = list(parsed.warnings)

        if coverage < 0.8:
            warnings.append(f"仅 {text_pages}/{page_count} 页包含文本层，可能需要 OCR 解析器。")

        if not chapters:
            warnings.append("没有识别出章节标题；导入后需要人工结构修正或自定义解析规则。")

        if not sections:
            warnings.append("没有识别出小节标题；检索仍可用，但章节过滤会受限。")

        counts = Counter(block.block_type.value for block in blocks)

        return PdfPreflightReport(
            file_name=pdf_path.name,
            suggested_title=suggested_title,
            sha256=sha256,
            file_size=pdf_path.stat().st_size,
            page_count=page_count,
            text_pages=text_pages,
            text_coverage=coverage,
            chapters=len(chapters),
            sections=len(sections),
            blocks=len(blocks),
            labels=len([block for block in blocks if block.label]),
            counts_by_type=dict(counts),
            duplicate_book_id=existing.id if existing is not None else None,
            duplicate_title=existing.title if existing is not None else None,
            warnings=warnings,
        )

    async def import_pdf(
        self,
        *,
        title: str,
        pdf_path: Path,
        force: bool = False,
    ) -> ImportResult:

        pdf_path = Path(pdf_path)

        if not pdf_path.is_file():
            raise IngestionError(f"PDF 不存在: {pdf_path}")

        sha256 = _sha256(pdf_path)

        existing = await self._books.get_by_sha256(sha256)

        if existing is not None and not force and existing.status == "ready":
            return ImportResult(
                book_id=existing.id,
                title=existing.title,
                sha256=existing.sha256,
                status=existing.status,
                duplicate=True,
            )

        saved = self._settings.books_dir / f"{sha256}.pdf"

        if existing is not None:
            await self._books.update_status(existing.id, "importing")

            book = existing

        else:
            book = await self._books.create(
                title=title,
                sha256=sha256,
                original_pdf_path=str(saved),
                status="importing",
            )

        if not saved.exists():
            shutil.copy2(pdf_path, saved)

        try:
            adapter = self._production_adapter(language="ch" if _pdf_looks_chinese(saved) else "en")

            parsed = await adapter.parse_pdf(saved, work_dir=self._settings.parsed_dir / book.id)

            parsed = parsed.model_copy(update={"book_id": book.id})

            return await self._finalize(book.id, title, sha256, parsed)

        except Exception:
            latest = await self._books.get(book.id)

            if latest is None or latest.status != "term_dictionary_failed":
                await self._books.update_status(book.id, "failed")

            raise

    async def import_parsed_directory(
        self,
        *,
        title: str,
        parsed_dir: Path,
        pdf_path: Path | None = None,
        force: bool = False,
    ) -> ImportResult:

        sha256: str | None = None

        existing = None

        saved: Path | None = None

        if pdf_path is not None:
            pdf_path = Path(pdf_path)

            if not pdf_path.is_file():
                raise IngestionError(f"PDF 不存在: {pdf_path}")

            sha256 = _sha256(pdf_path)

            existing = await self._books.get_by_sha256(sha256)

            if existing is not None and not force and existing.status == "ready":
                return ImportResult(
                    book_id=existing.id,
                    title=existing.title,
                    sha256=existing.sha256,
                    status=existing.status,
                    duplicate=True,
                )

            saved = self._settings.books_dir / f"{sha256}.pdf"

            if not saved.exists():
                shutil.copy2(pdf_path, saved)

        if pdf_path is None:
            artifacts = sorted(
                p for p in Path(parsed_dir).rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".json"}
            )
            if not artifacts:
                raise IngestionError("No Markdown/JSON parsing artifacts found")
            content_digest = hashlib.sha256()
            for artifact in artifacts:
                content_digest.update(artifact.relative_to(parsed_dir).as_posix().encode("utf-8"))
                content_digest.update(b"\0")
                content_digest.update(artifact.read_bytes())
            sha256 = content_digest.hexdigest()
            existing = await self._books.get_by_sha256(sha256)
            if existing is not None and not force and existing.status == "ready":
                return ImportResult(
                    book_id=existing.id, title=existing.title, sha256=sha256, status=existing.status, duplicate=True
                )
        if existing is not None:
            await self._books.update_status(existing.id, "importing")

            book = existing

        else:
            book = await self._books.create(
                title=title,
                sha256=sha256 or "",
                original_pdf_path=str(saved) if saved is not None else "",
                status="importing",
            )

        try:
            adapter: ParsedDirectoryAdapter = MinerUAdapter(
                python=self._settings.mineru_python,
                backend=self._settings.mineru_backend,
                method=self._settings.mineru_method,
                language="ch" if saved is not None and _pdf_looks_chinese(saved) else "en",
                formula=self._settings.mineru_formula_enabled,
                table=self._settings.mineru_table_enabled,
                model_source=self._settings.mineru_model_source,
                model_dir=self._settings.mineru_model_dir,
            )

            parsed = await adapter.parse_directory(Path(parsed_dir), book_id=book.id)

            return await self._finalize(book.id, title, sha256 or "", parsed)

        except Exception:
            latest = await self._books.get(book.id)

            if latest is None or latest.status != "term_dictionary_failed":
                await self._books.update_status(book.id, "failed")

            raise

    async def _finalize(
        self,
        book_id: str,
        title: str,
        sha256: str,
        parsed: ParsedDocument,
    ) -> ImportResult:

        existing_blocks = await self._blocks.list_for_book(book_id, limit=1)

        namespace_block_ids = not existing_blocks or existing_blocks[0].id.startswith(f"{book_id}:")

        existing_chapters = await self._chapters.list_by_book(book_id)

        namespace_chapter_ids = not existing_chapters or existing_chapters[0].id.startswith(f"{book_id}-")

        blocks = [
            b.model_copy(
                update={
                    "book_id": book_id,
                    "id": f"{book_id}:{b.id}" if namespace_block_ids else b.id,
                }
            )
            for b in parsed.blocks
        ]

        blocks = extract_labels(blocks)

        corrections = load_corrections(self._settings, book_id)

        if corrections is not None:
            blocks = apply_corrections(blocks, corrections)

        chapters, sections = build_chapter_sections(
            blocks,
            book_id=book_id,
            namespace_ids=namespace_chapter_ids,
        )

        if corrections is not None:
            chapters = apply_chapter_overrides(chapters, corrections)

        await self._chapters.replace_for_book(book_id, chapters)

        await self._sections.replace_for_book(book_id, sections)

        await self._blocks.replace_for_book(book_id, blocks)

        await self._fts.rebuild(book_id, blocks)

        await self._books.update_status(book_id, "detecting_language")

        language = detect_textbook_language(
            blocks,
            max_characters=self._settings.textbook_language_sample_chars,
        )

        await self._books.update_language(
            book_id,
            language=language.language,
            confidence=language.confidence,
            han_count=language.han_count,
            latin_count=language.latin_count,
            sample_version=language.sample_version,
        )

        dictionary = await self._build_term_dictionary(book_id, sections, blocks, force=True)

        objects, term_quality = await self._object_registry.rebuild(
            book_id=book_id,
            blocks=blocks,
            sections=await self._sections.list_by_book(book_id),
        )

        relation_count = await self._relation_builder.rebuild(book_id=book_id, blocks=blocks)

        await self._mark_derived_assets(
            book_id=book_id,
            blocks=blocks,
            term_count=dictionary.terms,
            object_count=len(objects),
            relation_count=relation_count,
        )

        report = build_review_report(
            book_id=book_id,
            blocks=blocks,
            chapters=chapters,
            sections=sections,
            warnings=parsed.warnings,
        )

        await self._books.update_status(book_id, "ready")

        await self._record_parse_manifest(book_id, sha256, parsed, blocks)

        logger.info("教材 %s 导入完成：%d 块 / %d 章 / %d 节", book_id, len(blocks), len(chapters), len(sections))

        return ImportResult(
            book_id=book_id,
            title=title,
            sha256=sha256,
            status="ready",
            chapters=len(chapters),
            sections=len(sections),
            blocks=len(blocks),
            report=report,
            language=language.language,
            language_confidence=language.confidence,
            dictionary_terms=dictionary.terms,
            dictionary_sections_completed=dictionary.sections_completed,
            dictionary_sections_total=dictionary.sections_total,
            object_count=len(objects),
            relation_count=relation_count,
            term_quality_status=term_quality,
        )

    async def _build_term_dictionary(
        self,
        book_id: str,
        sections: list[SectionSpec],
        blocks: list[DocumentBlock],
        *,
        force: bool,
    ) -> TermDictionaryBuildResult:

        await self._books.update_status(book_id, "building_term_dictionary")

        await self._books.update_term_progress(
            book_id,
            status="building",
            total=len(sections),
            completed=0,
        )

        async def progress(completed: int, total: int, failed_section: str | None) -> None:

            await self._books.update_term_progress(
                book_id,
                status="building",
                total=total,
                completed=completed,
                failed=1 if failed_section else 0,
                error=f"小节 {failed_section} 抽取失败" if failed_section else None,
            )

        try:
            result = await self._term_builder.build(
                book_id=book_id,
                sections=sections,
                blocks=blocks,
                progress=progress,
                force=force,
            )

        except TermDictionaryBuildError as exc:
            await self._books.update_status(book_id, "term_dictionary_failed")

            current = await self._books.get(book_id)

            await self._books.update_term_progress(
                book_id,
                status="failed",
                total=len(sections),
                completed=current.term_sections_completed if current else 0,
                failed=max(1, current.term_sections_failed if current else 1),
                error=str(exc),
            )

            raise

        await self._books.update_term_progress(
            book_id,
            status="ready",
            total=result.sections_total,
            completed=result.sections_completed,
        )

        return result

    async def retry_term_dictionary(self, book_id: str) -> ImportResult:

        book = await self._books.get(book_id)

        if book is None:
            raise IngestionError(f"教材不存在: {book_id}")

        blocks = await self._blocks.list_for_book(book_id)

        section_rows = await self._sections.list_by_book(book_id)

        sections = [_section_spec(row) for row in section_rows]

        result = await self._build_term_dictionary(book_id, sections, blocks, force=False)

        objects, term_quality = await self._object_registry.rebuild(
            book_id=book_id,
            blocks=blocks,
            sections=await self._sections.list_by_book(book_id),
        )

        relation_count = await self._relation_builder.rebuild(book_id=book_id, blocks=blocks)

        await self._mark_derived_assets(
            book_id=book_id,
            blocks=blocks,
            term_count=result.terms,
            object_count=len(objects),
            relation_count=relation_count,
        )

        await self._books.update_status(book_id, "ready")

        return ImportResult(
            book_id=book.id,
            title=book.title,
            sha256=book.sha256,
            status="ready",
            blocks=len(blocks),
            sections=len(sections),
            dictionary_terms=result.terms,
            dictionary_sections_completed=result.sections_completed,
            dictionary_sections_total=result.sections_total,
            language=book.language,
            language_confidence=book.language_confidence,
            object_count=len(objects),
            relation_count=relation_count,
            term_quality_status=term_quality,
        )

    def _production_adapter(self, *, language: str) -> ParserAdapter:

        if self._adapter is not None:
            return self._adapter

        if self._settings.app_env == "test" or self._settings.textbook_parser_backend == "pymupdf":
            return PdfTextAdapter()

        if self._settings.textbook_parser_backend != "mineru":
            raise IngestionError(f"未知教材解析后端: {self._settings.textbook_parser_backend}")

        return MinerUAdapter(
            python=self._settings.mineru_python,
            backend=self._settings.mineru_backend,
            method=self._settings.mineru_method,
            language=language,
            formula=self._settings.mineru_formula_enabled,
            table=self._settings.mineru_table_enabled,
            model_source=self._settings.mineru_model_source,
            model_dir=self._settings.mineru_model_dir,
        )

    async def _record_parse_manifest(
        self,
        book_id: str,
        sha256: str,
        parsed: ParsedDocument,
        blocks: list[DocumentBlock],
    ) -> None:

        config_json = dict(parsed.parser_config)

        config_hash = hashlib.sha256(
            json.dumps(config_json, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

        invalid_controls = sum(bool(re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", block.text)) for block in blocks)

        await self._parse_manifests.activate_ready(
            book_id=book_id,
            book_sha256=sha256,
            parser_name=parsed.parser_name,
            parser_version=parsed.parser_version,
            config_hash=config_hash,
            config_json=config_json,
            artifact_hash=parsed.artifact_hash,
            artifact_dir=parsed.source_dir,
            page_count=parsed.page_count,
            block_count=len(blocks),
            formula_count=sum(block.block_type.value == "formula" for block in blocks),
            quality_json={
                "invalid_control_blocks": invalid_controls,
                "replacement_character_blocks": sum("�" in block.text for block in blocks),
                "max_block_characters": max((len(block.text) for block in blocks), default=0),
                "warnings": parsed.warnings,
            },
        )

    async def list_parse_manifests(self, book_id: str) -> list[object]:

        return list(await self._parse_manifests.list_for_book(book_id))

    # ---- 修正 ----

    async def apply_corrections_yaml(self, book_id: str, yaml_text: str) -> ImportResult:

        corrections = parse_corrections(yaml_text)

        save_corrections(self._settings, book_id, corrections)

        book = await self._books.get(book_id)

        if book is None:
            raise IngestionError(f"教材不存在: {book_id}")

        blocks = await self._blocks.list_for_book(book_id)

        blocks = apply_corrections(blocks, corrections)

        existing_chapters = await self._chapters.list_by_book(book_id)

        namespace_chapter_ids = not existing_chapters or existing_chapters[0].id.startswith(f"{book_id}-")

        chapters, sections = build_chapter_sections(
            blocks,
            book_id=book_id,
            namespace_ids=namespace_chapter_ids,
        )

        chapters = apply_chapter_overrides(chapters, corrections)

        await self._chapters.replace_for_book(book_id, chapters)

        await self._sections.replace_for_book(book_id, sections)

        await self._blocks.replace_for_book(book_id, blocks)

        await self._fts.rebuild(book_id, blocks)

        language = detect_textbook_language(
            blocks,
            max_characters=self._settings.textbook_language_sample_chars,
        )

        await self._books.update_language(
            book_id,
            language=language.language,
            confidence=language.confidence,
            han_count=language.han_count,
            latin_count=language.latin_count,
            sample_version=language.sample_version,
        )

        dictionary = await self._build_term_dictionary(book_id, sections, blocks, force=True)

        objects, term_quality = await self._object_registry.rebuild(
            book_id=book_id,
            blocks=blocks,
            sections=await self._sections.list_by_book(book_id),
        )

        relation_count = await self._relation_builder.rebuild(book_id=book_id, blocks=blocks)

        await self._mark_derived_assets(
            book_id=book_id,
            blocks=blocks,
            term_count=dictionary.terms,
            object_count=len(objects),
            relation_count=relation_count,
        )

        await self._books.update_status(book_id, "ready")

        report = build_review_report(book_id=book_id, blocks=blocks, chapters=chapters, sections=sections)

        return ImportResult(
            book_id=book_id,
            title=book.title,
            sha256=book.sha256,
            status=book.status,
            chapters=len(chapters),
            sections=len(sections),
            blocks=len(blocks),
            report=report,
            language=language.language,
            language_confidence=language.confidence,
            dictionary_terms=dictionary.terms,
            dictionary_sections_completed=dictionary.sections_completed,
            dictionary_sections_total=dictionary.sections_total,
            object_count=len(objects),
            relation_count=relation_count,
            term_quality_status=term_quality,
        )

    async def rebuild_retrieval_assets(self, book_id: str) -> ImportResult:

        book = await self._books.get(book_id)

        if book is None:
            raise IngestionError(f"教材不存在: {book_id}")

        blocks = await self._blocks.list_for_book(book_id)

        sections = await self._sections.list_by_book(book_id)

        objects, term_quality = await self._object_registry.rebuild(
            book_id=book_id,
            blocks=blocks,
            sections=sections,
        )

        relation_count = await self._relation_builder.rebuild(book_id=book_id, blocks=blocks)

        terms = await self._terms.list_for_book(book_id)

        await self._mark_derived_assets(
            book_id=book_id,
            blocks=blocks,
            term_count=len(terms),
            object_count=len(objects),
            relation_count=relation_count,
        )

        return ImportResult(
            book_id=book.id,
            title=book.title,
            sha256=book.sha256,
            status=book.status,
            blocks=len(blocks),
            sections=len(sections),
            dictionary_terms=len(terms),
            object_count=len(objects),
            relation_count=relation_count,
            term_quality_status=term_quality,
            language=book.language,
            language_confidence=book.language_confidence,
        )

    async def _mark_derived_assets(
        self,
        *,
        book_id: str,
        blocks: list[DocumentBlock],
        term_count: int,
        object_count: int,
        relation_count: int,
    ) -> None:

        content_hash = _blocks_hash(blocks)

        versions = {
            "lexical": ("fts5-v1", len(blocks)),
            "term": ("term-v1.5", term_count),
            "object": (self._settings.textbook_object_parser_version, object_count),
            "relation": ("relation-v2.0.1", relation_count),
        }

        for asset_type, (version, count) in versions.items():
            await self._manifests.upsert(
                book_id=book_id,
                asset_type=asset_type,
                version=version,
                book_content_hash=content_hash,
                object_schema_version=self._settings.textbook_object_parser_version,
                chunk_version=None,
                model=None,
                dimensions=None,
                normalization=None,
                status="ready",
                expected_count=count,
                actual_count=count,
                resume_cursor=count,
                error=None,
                activated_at=datetime.now(UTC),
            )

            await self._manifests.mark_other_versions_stale(book_id, asset_type, version)

    # ---- 查询 ----

    async def list_books(self) -> list[Book]:

        return await self._books.list()

    async def get_book(self, book_id: str) -> Book | None:

        return await self._books.get(book_id)

    async def locate(
        self,
        book_id: str,
        *,
        page: int | None = None,
        label: str | None = None,
        heading: str | None = None,
    ) -> LocateResult:

        if page is not None:
            blocks = await self._blocks.list_by_page(book_id, page)

            return LocateResult(kind=f"page {page}", blocks=blocks, count=len(blocks))

        if label:
            parsed = parse_label(label)

            if parsed.kind is None and parsed.ambiguity:
                return LocateResult(
                    kind="ambiguous_label",
                    confidence=parsed.confidence,
                    ambiguity=parsed.ambiguity,
                    reason_codes=parsed.reasons,
                    raw_reference=label,
                )

            lookup = parsed.canonical_label or label

            blocks = await self._blocks.list_by_label(book_id, lookup)

            if not blocks and lookup != label:
                blocks = await self._blocks.list_by_label(book_id, label)

            return LocateResult(
                kind=f"label {lookup}",
                blocks=blocks,
                count=len(blocks),
                confidence=parsed.confidence,
                ambiguity=parsed.ambiguity,
                reason_codes=parsed.reasons,
                raw_reference=label,
            )

        if heading:
            all_blocks = await self._blocks.list_for_book(book_id)

            matched = [
                b
                for b in all_blocks
                if heading.lower() in " ".join(b.heading_path).lower()
                or (b.block_type.value == "heading" and heading.lower() in b.text.lower())
            ]

            return LocateResult(kind=f"heading {heading}", blocks=matched, count=len(matched))

        return LocateResult(kind="empty")

    async def search(self, book_id: str, query: str, *, limit: int = 20) -> list[SearchHit]:

        return await self._fts.search(book_id, query, limit=limit)

    async def search_terms(self, book_id: str, terms: list[str], *, limit: int = 20) -> list[SearchHit]:

        return await self._fts.search_terms(book_id, terms, limit=limit)

    async def get_review(self, book_id: str) -> StructureReviewReport | None:

        book = await self._books.get(book_id)

        if book is None:
            return None

        blocks = await self._blocks.list_for_book(book_id)

        chapters = await self._chapters.list_by_book(book_id)

        sections = []

        for chapter in chapters:
            sections.extend(await self._sections.list_by_chapter(chapter.id))

        return build_review_report(
            book_id=book_id,
            blocks=blocks,
            chapters=[_chapter_spec(c) for c in chapters],
            sections=[_section_spec(s) for s in sections],
        )

    async def render_page_image(self, book_id: str, page: int, *, dpi: int = 150) -> Path:

        book = await self._books.get(book_id)

        if book is None or not book.original_pdf_path:
            raise IngestionError(f"教材 {book_id} 无原 PDF")

        pdf_path = Path(book.original_pdf_path)

        if not pdf_path.is_file():
            raise IngestionError(f"原 PDF 丢失: {pdf_path}")

        out_dir = self._settings.page_images_dir / book_id

        out_dir.mkdir(parents=True, exist_ok=True)

        out = out_dir / f"p{page}.png"

        if out.exists():
            return out

        document = fitz.open(str(pdf_path))

        try:
            if page < 1 or page > document.page_count:
                raise IngestionError(f"页码越界: {page}（共 {document.page_count} 页）")

            pix = document[page - 1].get_pixmap(dpi=dpi)

            pix.save(str(out))

        finally:
            document.close()

        return out


def _sha256(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _blocks_hash(blocks: list[DocumentBlock]) -> str:

    digest = hashlib.sha256()

    for block in sorted(blocks, key=lambda value: value.order_index):
        digest.update(block.id.encode())

        digest.update(b"\0")

        digest.update(block.text.encode())

        digest.update(b"\0")

    return digest.hexdigest()


def _pdf_page_texts(pdf_path: Path) -> list[str]:

    document = fitz.open(str(pdf_path))

    try:
        return [document[i].get_text("text") or "" for i in range(document.page_count)]

    finally:
        document.close()


def _pdf_looks_chinese(pdf_path: Path) -> bool:
    """Cheap language hint only; MinerU remains responsible for actual recognition."""

    document = fitz.open(str(pdf_path))

    try:
        sample = "".join(
            (document[index].get_text("text") or "")[:4000] for index in range(min(8, document.page_count))
        )

    finally:
        document.close()

    han = sum("\u3400" <= char <= "\u9fff" for char in sample)

    latin = sum(char.isascii() and char.isalpha() for char in sample)

    return han > max(20, latin // 4)


def _chapter_spec(row: Chapter) -> ChapterSpec:

    from structured_math_retrieval.ingestion.structure import ChapterSpec

    return ChapterSpec(
        chapter_id=row.id,
        index=row.index,
        title=row.title,
        start_page=row.start_page or 1,
        end_page=row.end_page or 1,
    )


def _section_spec(row: Section) -> SectionSpec:

    from structured_math_retrieval.ingestion.structure import SectionSpec

    return SectionSpec(
        section_id=row.id,
        chapter_id=row.chapter_id,
        index=row.index,
        title=row.title,
        start_page=row.start_page or 1,
        end_page=row.end_page or 1,
    )
