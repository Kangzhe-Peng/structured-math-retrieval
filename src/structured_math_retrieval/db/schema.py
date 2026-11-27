"""Retrieval-only SQLAlchemy schema; no learner, Tutor, Codex or conversation tables."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _uuid() -> str:

    return uuid.uuid4().hex


def _utcnow() -> datetime:

    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Book(Base):
    """教材（原 PDF 与解析结果的入口）。"""

    __tablename__ = "books"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    title: Mapped[str] = mapped_column(String(512))

    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True)

    original_pdf_path: Mapped[str] = mapped_column(String(1024))

    parsed_dir_path: Mapped[str | None] = mapped_column(String(1024))

    status: Mapped[str] = mapped_column(String(32), default="importing")

    language: Mapped[str] = mapped_column(String(16), default="unknown")

    language_confidence: Mapped[float] = mapped_column(Float, default=0.0)

    language_han_count: Mapped[int] = mapped_column(Integer, default=0)

    language_latin_count: Mapped[int] = mapped_column(Integer, default=0)

    language_sample_version: Mapped[str] = mapped_column(String(32), default="v1")

    term_index_status: Mapped[str] = mapped_column(String(32), default="pending")

    term_sections_total: Mapped[int] = mapped_column(Integer, default=0)

    term_sections_completed: Mapped[int] = mapped_column(Integer, default=0)

    term_sections_failed: Mapped[int] = mapped_column(Integer, default=0)

    term_index_error: Mapped[str | None] = mapped_column(Text)

    term_quality_status: Mapped[str] = mapped_column(String(32), default="unassessed")

    object_registry_status: Mapped[str] = mapped_column(String(32), default="pending")

    object_schema_version: Mapped[str] = mapped_column(String(32), default="v2.0.1")

    active_parse_manifest_id: Mapped[str | None] = mapped_column(String(32), index=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class Chapter(Base):
    __tablename__ = "chapters"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    index: Mapped[int] = mapped_column(Integer)

    title: Mapped[str] = mapped_column(String(512))

    start_page: Mapped[int | None] = mapped_column(Integer)

    end_page: Mapped[int | None] = mapped_column(Integer)

    usable: Mapped[bool] = mapped_column(Boolean, default=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    __table_args__ = (UniqueConstraint("book_id", "index", name="uq_chapters_book_index"),)


class Section(Base):
    __tablename__ = "sections"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    chapter_id: Mapped[str] = mapped_column(ForeignKey("chapters.id"), index=True)

    index: Mapped[int] = mapped_column(Integer)

    title: Mapped[str] = mapped_column(String(512))

    start_page: Mapped[int | None] = mapped_column(Integer)

    end_page: Mapped[int | None] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    __table_args__ = (UniqueConstraint("chapter_id", "index", name="uq_sections_chapter_index"),)


class DocumentBlock(Base):
    __tablename__ = "document_blocks"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    page_start: Mapped[int] = mapped_column(Integer)

    page_end: Mapped[int] = mapped_column(Integer)

    order_index: Mapped[int] = mapped_column(Integer)

    block_type: Mapped[str] = mapped_column(String(32))

    label: Mapped[str | None] = mapped_column(String(256))

    heading_path: Mapped[list[str]] = mapped_column(JSON, default=list)

    text: Mapped[str] = mapped_column(Text)

    raw_text: Mapped[str | None] = mapped_column(Text)

    bbox: Mapped[list[float] | None] = mapped_column(JSON)

    source_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    __table_args__ = (
        UniqueConstraint("book_id", "order_index", name="uq_document_blocks_book_order"),
        UniqueConstraint("book_id", "id", name="uq_document_blocks_book_id"),
    )


class DocumentEmbedding(Base):
    """Local vector index row for a structure-aware retrieval chunk."""

    __tablename__ = "document_embeddings"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    chunk_id: Mapped[str] = mapped_column(String(64), index=True)

    block_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    chunk_text: Mapped[str] = mapped_column(Text)

    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    text_hash: Mapped[str] = mapped_column(String(64))

    model: Mapped[str] = mapped_column(String(256))

    dimensions: Mapped[int] = mapped_column(Integer)

    index_version: Mapped[str] = mapped_column(String(128), index=True)

    vector: Mapped[bytes] = mapped_column(LargeBinary)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    __table_args__ = (
        UniqueConstraint("book_id", "chunk_id", "index_version", name="uq_embeddings_book_chunk_version"),
    )


class QueryEmbeddingCache(Base):
    """Persistent cache for remote query embeddings used by interactive/eval replay."""

    __tablename__ = "query_embedding_cache"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    model: Mapped[str] = mapped_column(String(256))

    dimensions: Mapped[int] = mapped_column(Integer)

    query_hash: Mapped[str] = mapped_column(String(64), index=True)

    vector: Mapped[bytes] = mapped_column(LargeBinary)

    use_count: Mapped[int] = mapped_column(Integer, default=0)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    last_used_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    __table_args__ = (
        UniqueConstraint(
            "model",
            "dimensions",
            "query_hash",
            name="uq_query_embedding_cache_identity",
        ),
    )


class TextbookParseManifest(Base):
    """Immutable record for one parser attempt; only ready rows may be activated."""

    __tablename__ = "textbook_parse_manifests"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    book_sha256: Mapped[str] = mapped_column(String(64), index=True)

    parser_name: Mapped[str] = mapped_column(String(64), index=True)

    parser_version: Mapped[str] = mapped_column(String(64))

    config_hash: Mapped[str] = mapped_column(String(64))

    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    artifact_hash: Mapped[str | None] = mapped_column(String(64))

    artifact_dir: Mapped[str | None] = mapped_column(String(1024))

    status: Mapped[str] = mapped_column(String(32), default="building", index=True)

    page_count: Mapped[int | None] = mapped_column(Integer)

    block_count: Mapped[int] = mapped_column(Integer, default=0)

    formula_count: Mapped[int] = mapped_column(Integer, default=0)

    quality_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    error: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        UniqueConstraint(
            "book_id",
            "parser_name",
            "parser_version",
            "config_hash",
            "artifact_hash",
            name="uq_textbook_parse_manifest_artifact",
        ),
    )


class MathTerm(Base):
    """Evidence-backed mathematical term extracted from one textbook."""

    __tablename__ = "math_terms"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    canonical_term: Mapped[str] = mapped_column(String(512))

    normalized_term: Mapped[str] = mapped_column(String(512), index=True)

    aliases: Mapped[list[str]] = mapped_column(JSON, default=list)

    term_type: Mapped[str] = mapped_column(String(64), default="concept")

    definition_block_id: Mapped[str | None] = mapped_column(String(64), index=True)

    section_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    evidence_block_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    object_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    confidence: Mapped[float] = mapped_column(Float, default=1.0)

    source: Mapped[str] = mapped_column(String(32), default="deterministic")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    __table_args__ = (UniqueConstraint("book_id", "normalized_term", name="uq_math_terms_book_normalized"),)


class MathTermExtractionRun(Base):
    """Idempotent, resumable extraction record for one section/model input."""

    __tablename__ = "math_term_extraction_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    section_id: Mapped[str] = mapped_column(String(64), index=True)

    input_hash: Mapped[str] = mapped_column(String(64), index=True)

    model: Mapped[str] = mapped_column(String(128))

    thinking: Mapped[str] = mapped_column(String(32), default="enabled")

    schema_version: Mapped[str] = mapped_column(String(32), default="v1")

    status: Mapped[str] = mapped_column(String(32), index=True)

    result_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    error: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    __table_args__ = (
        UniqueConstraint(
            "book_id",
            "section_id",
            "input_hash",
            "model",
            "schema_version",
            name="uq_math_term_runs_input_model",
        ),
    )


class TextbookObject(Base):
    """Stable mathematical object assembled from one or more immutable source blocks."""

    __tablename__ = "textbook_objects"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    section_id: Mapped[str | None] = mapped_column(String(64), index=True)

    alignment_key: Mapped[str] = mapped_column(String(768), index=True)

    source_block_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    object_type: Mapped[str] = mapped_column(String(32), index=True)

    canonical_label: Mapped[str | None] = mapped_column(String(256), index=True)

    display_name: Mapped[str | None] = mapped_column(String(512))

    heading_path: Mapped[list[str]] = mapped_column(JSON, default=list)

    page_start: Mapped[int | None] = mapped_column(Integer)

    page_end: Mapped[int | None] = mapped_column(Integer)

    statement_block_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    proof_block_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    body_block_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    content_hash: Mapped[str] = mapped_column(String(64), index=True)

    structure_version: Mapped[str] = mapped_column(String(32), default="v1")

    parser_version: Mapped[str] = mapped_column(String(32), default="v2.0.1")

    confidence: Mapped[float] = mapped_column(Float, default=1.0)

    status: Mapped[str] = mapped_column(String(32), default="active", index=True)

    superseded_by: Mapped[str | None] = mapped_column(String(32))

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    __table_args__ = (
        UniqueConstraint("book_id", "alignment_key", "content_hash", name="uq_textbook_object_alignment_hash"),
    )


class TermQualityReport(Base):
    __tablename__ = "term_quality_reports"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    schema_version: Mapped[str] = mapped_column(String(32), index=True)

    status: Mapped[str] = mapped_column(String(32), index=True)

    explicit_objects_total: Mapped[int] = mapped_column(Integer, default=0)

    explicit_objects_matched: Mapped[int] = mapped_column(Integer, default=0)

    evidence_total: Mapped[int] = mapped_column(Integer, default=0)

    evidence_valid: Mapped[int] = mapped_column(Integer, default=0)

    aliases_sampled: Mapped[int] = mapped_column(Integer, default=0)

    aliases_valid: Mapped[int] = mapped_column(Integer, default=0)

    empty_section_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)


class RetrievalEvaluationDataset(Base):
    __tablename__ = "retrieval_evaluation_datasets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    name: Mapped[str] = mapped_column(String(256), unique=True)

    split: Mapped[str] = mapped_column(String(32), index=True)

    status: Mapped[str] = mapped_column(String(32), default="draft", index=True)

    book_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    schema_version: Mapped[str] = mapped_column(String(32), default="v2.0.0")

    prompt_hash: Mapped[str | None] = mapped_column(String(64))

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class RetrievalEvaluationCase(Base):
    __tablename__ = "retrieval_evaluation_cases"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    dataset_id: Mapped[str] = mapped_column(ForeignKey("retrieval_evaluation_datasets.id"), index=True)

    ordinal: Mapped[int] = mapped_column(Integer, default=0)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    chapter_id: Mapped[str | None] = mapped_column(String(64), index=True)

    user_message: Mapped[str] = mapped_column(Text)

    focus_ref: Mapped[str | None] = mapped_column(String(256))

    source_requirement: Mapped[str] = mapped_column(String(64), default="textbook_required")

    expected_section_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    expected_primary_object_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    acceptable_object_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    forbidden_object_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    max_primary: Mapped[int] = mapped_column(Integer, default=2)

    expected_mode: Mapped[str] = mapped_column(String(64))

    expected_status: Mapped[str] = mapped_column(String(32))

    relation_type: Mapped[str | None] = mapped_column(String(32))

    relation_direction: Mapped[str | None] = mapped_column(String(32))

    expected_dependency_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    evidence_block_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    query_style: Mapped[str] = mapped_column(String(64), default="legacy", index=True)

    target_keywords: Mapped[list[str]] = mapped_column(JSON, default=list)

    distractor_keywords: Mapped[list[str]] = mapped_column(JSON, default=list)

    banned_anchor_terms: Mapped[list[str]] = mapped_column(JSON, default=list)

    authoring_notes: Mapped[str | None] = mapped_column(Text)

    review_notes: Mapped[str | None] = mapped_column(Text)

    review_status: Mapped[str] = mapped_column(String(32), default="pending", index=True)

    revision: Mapped[int] = mapped_column(Integer, default=1)

    tags: Mapped[list[str]] = mapped_column(JSON, default=list)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class RetrievalEvaluationRun(Base):
    __tablename__ = "retrieval_evaluation_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    dataset_id: Mapped[str | None] = mapped_column(String(32), index=True)

    case_id: Mapped[str | None] = mapped_column(String(32), index=True)

    session_id: Mapped[str | None] = mapped_column(String(64), index=True)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    query_hash: Mapped[str] = mapped_column(String(64), index=True)

    retrieval_profile: Mapped[str] = mapped_column(String(32), default="default", index=True)

    retrieval_mode: Mapped[str] = mapped_column(String(64))

    threshold_version: Mapped[str] = mapped_column(String(32))

    index_versions: Mapped[dict[str, str]] = mapped_column(JSON, default=dict)

    resolution_status: Mapped[str] = mapped_column(String(32))

    candidate_count: Mapped[int] = mapped_column(Integer, default=0)

    rerank_count: Mapped[int] = mapped_column(Integer, default=0)

    primary_count: Mapped[int] = mapped_column(Integer, default=0)

    dependency_count: Mapped[int] = mapped_column(Integer, default=0)

    supplemental_count: Mapped[int] = mapped_column(Integer, default=0)

    latency_ms: Mapped[int | None] = mapped_column(Integer)

    selected_object_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    result_payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    review_status: Mapped[str] = mapped_column(String(32), default="pending", index=True)

    review_notes: Mapped[str | None] = mapped_column(Text)

    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)


class RetrievalCandidateTrace(Base):
    __tablename__ = "retrieval_candidate_traces"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    run_id: Mapped[str] = mapped_column(ForeignKey("retrieval_evaluation_runs.id"), index=True)

    source_id: Mapped[str] = mapped_column(String(128))

    object_id: Mapped[str | None] = mapped_column(String(32), index=True)

    source_type: Mapped[str] = mapped_column(String(32))

    rank: Mapped[int] = mapped_column(Integer)

    channel_rank: Mapped[int | None] = mapped_column(Integer)

    raw_score: Mapped[float] = mapped_column(Float, default=0.0)

    feature_scores: Mapped[dict[str, float]] = mapped_column(JSON, default=dict)

    fused_score: Mapped[float] = mapped_column(Float, default=0.0)

    evidence_tier: Mapped[str] = mapped_column(String(32), default="weak")

    decision: Mapped[str] = mapped_column(String(32), default="candidate")

    reason_codes: Mapped[list[str]] = mapped_column(JSON, default=list)

    representation: Mapped[str | None] = mapped_column(String(32))

    hydrated_chars: Mapped[int] = mapped_column(Integer, default=0)

    tutor_used: Mapped[bool] = mapped_column(Boolean, default=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class TextbookObjectRelation(Base):
    __tablename__ = "textbook_object_relations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    source_object_id: Mapped[str] = mapped_column(ForeignKey("textbook_objects.id"), index=True)

    target_object_id: Mapped[str] = mapped_column(ForeignKey("textbook_objects.id"), index=True)

    relation_type: Mapped[str] = mapped_column(String(32), index=True)

    evidence_block_ids: Mapped[list[str]] = mapped_column(JSON, default=list)

    generation_method: Mapped[str] = mapped_column(String(64), default="deterministic")

    confidence: Mapped[float] = mapped_column(Float, default=1.0)

    review_status: Mapped[str] = mapped_column(String(32), default="approved", index=True)

    schema_version: Mapped[str] = mapped_column(String(32), default="v2.0.1")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    __table_args__ = (
        UniqueConstraint(
            "source_object_id",
            "target_object_id",
            "relation_type",
            "schema_version",
            name="uq_textbook_relation_version",
        ),
    )


class TextbookIndexManifest(Base):
    __tablename__ = "textbook_index_manifests"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    asset_type: Mapped[str] = mapped_column(String(32), index=True)

    version: Mapped[str] = mapped_column(String(128), index=True)

    book_content_hash: Mapped[str] = mapped_column(String(64))

    object_schema_version: Mapped[str | None] = mapped_column(String(32))

    chunk_version: Mapped[str | None] = mapped_column(String(64))

    model: Mapped[str | None] = mapped_column(String(256))

    dimensions: Mapped[int | None] = mapped_column(Integer)

    normalization: Mapped[str | None] = mapped_column(String(64))

    status: Mapped[str] = mapped_column(String(32), default="missing", index=True)

    expected_count: Mapped[int] = mapped_column(Integer, default=0)

    actual_count: Mapped[int] = mapped_column(Integer, default=0)

    resume_cursor: Mapped[int] = mapped_column(Integer, default=0)

    error: Mapped[str | None] = mapped_column(Text)

    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    __table_args__ = (UniqueConstraint("book_id", "asset_type", "version", name="uq_textbook_manifest_version"),)


class TextbookObjectEvent(Base):
    __tablename__ = "textbook_object_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    session_id: Mapped[str] = mapped_column(String(64), index=True)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    object_id: Mapped[str | None] = mapped_column(String(32), index=True)

    retrieval_run_id: Mapped[str | None] = mapped_column(String(32), index=True)

    event_type: Mapped[str] = mapped_column(String(32), index=True)

    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)


class StructureCorrection(Base):
    """人工结构修正（任何重新解析不得覆盖人工修正）。"""

    __tablename__ = "structure_corrections"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    book_id: Mapped[str] = mapped_column(ForeignKey("books.id"), index=True)

    correction_type: Mapped[str] = mapped_column(String(32))

    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
