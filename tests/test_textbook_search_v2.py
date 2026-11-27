from __future__ import annotations

import pytest

from structured_math_retrieval.db.repositories.books import BookRepository
from structured_math_retrieval.db.repositories.chapters import ChapterRepository, SectionRepository
from structured_math_retrieval.db.repositories.embeddings import DocumentEmbeddingRepository
from structured_math_retrieval.db.repositories.math_terms import MathTermRepository
from structured_math_retrieval.db.repositories.textbook_v2 import (
    IndexManifestRepository,
    RetrievalEvaluationRepository,
    TermQualityReportRepository,
    TextbookObjectRepository,
    TextbookRelationRepository,
)
from structured_math_retrieval.ingestion.structure import ChapterSpec, SectionSpec
from structured_math_retrieval.models.document import BlockType, DocumentBlock
from structured_math_retrieval.providers.embedding.client import EmbeddingResult
from structured_math_retrieval.services.embedding_index_service import EmbeddingIndexService
from structured_math_retrieval.textbook_search.eval_runner import paired_bootstrap, scan_query_literals
from structured_math_retrieval.textbook_search.evaluation import RetrievalEvaluationService
from structured_math_retrieval.textbook_search.models import (
    ContextObject,
    CurrentLearningState,
    SourceCandidate,
    SourceType,
)
from structured_math_retrieval.textbook_search.object_registry import TextbookObjectRegistryService
from structured_math_retrieval.textbook_search.query_planner import build_search_request
from structured_math_retrieval.textbook_search.ranker import rerank_candidates
from structured_math_retrieval.textbook_search.relations import TextbookRelationService, _contains_label_reference
from structured_math_retrieval.textbook_search.working_set import WorkingSetService


def _block(
    block_id: str,
    order: int,
    block_type: BlockType,
    text: str,
    *,
    label: str | None = None,
) -> DocumentBlock:
    return DocumentBlock(
        id=block_id,
        book_id="book",
        page_start=1,
        page_end=1,
        order_index=order,
        block_type=block_type,
        label=label,
        heading_path=["Foundations"],
        text=text,
    )


async def test_object_sync_reactivates_matching_stale_uuid(session_factory) -> None:
    book = await BookRepository(session_factory).create(
        title="Book", sha256="object-reactivation-book", original_pdf_path="", status="ready"
    )
    repository = TextbookObjectRepository(session_factory)
    spec = {
        "section_id": None,
        "alignment_key": "theorem:1",
        "source_block_ids": ["b1"],
        "object_type": "theorem",
        "canonical_label": "Theorem 1",
        "display_name": "Result",
        "heading_path": ["Section"],
        "page_start": 1,
        "page_end": 1,
        "statement_block_ids": ["b1"],
        "proof_block_ids": [],
        "body_block_ids": ["b1"],
        "content_hash": "a" * 64,
        "structure_version": "v2-contiguous-body",
        "parser_version": "v2.0.1",
        "confidence": 1.0,
        "status": "active",
        "superseded_by": None,
    }
    original = (await repository.sync(book.id, [spec]))[0]
    await repository.sync(book.id, [])

    restored = (await repository.sync(book.id, [spec]))[0]

    assert restored.id == original.id
    assert restored.status == "active"


async def test_evaluation_run_records_retrieval_profile(session_factory) -> None:
    book = await BookRepository(session_factory).create(
        title="Book", sha256="evaluation-profile-book", original_pdf_path="", status="ready"
    )
    repository = RetrievalEvaluationRepository(session_factory)
    run = await repository.create_run(
        dataset_id=None,
        case_id=None,
        session_id="evaluation:semantic_only:case",
        book_id=book.id,
        query_hash="a" * 64,
        retrieval_profile="semantic_only",
        retrieval_mode="broad_discovery",
        threshold_version="v2.0.1",
        index_versions={},
        resolution_status="resolved",
        candidate_count=3,
        rerank_count=3,
        primary_count=1,
        dependency_count=0,
        supplemental_count=0,
        latency_ms=10,
        selected_object_ids=[],
        metrics_json={},
    )

    assert run.retrieval_profile == "semantic_only"
    assert (await repository.list_runs(limit=1))[0].retrieval_profile == "semantic_only"
    annotated = await repository.annotate_run(
        run.id,
        dataset_id="dataset",
        case_id="case",
        metrics={"f1": 1.0},
        result_payload={"primary_objects": [{"object_id": "object"}]},
    )
    assert annotated is not None
    assert annotated.result_payload["primary_objects"][0]["object_id"] == "object"
    reviewed = await repository.set_run_review(run.id, status="approved", notes="valid result")
    assert reviewed is not None
    assert reviewed.review_status == "approved"
    assert reviewed.review_notes == "valid result"
    assert reviewed.reviewed_at is not None


async def test_sealed_dataset_requires_review_then_becomes_immutable(session_factory) -> None:
    book = await BookRepository(session_factory).create(
        title="Sealed Book",
        sha256="sealed-freeze-book",
        original_pdf_path="",
        status="ready",
    )
    repository = RetrievalEvaluationRepository(session_factory)
    dataset = await repository.get_or_create_dataset(
        name="sealed-freeze-test",
        split="sealed",
        book_ids=[book.id],
        prompt_hash="authoring-prompt",
    )
    case = await repository.append_case(
        dataset.id,
        {
            "book_id": book.id,
            "chapter_id": None,
            "user_message": "请定位并说明教材中的这个正式结论。",
            "focus_ref": None,
            "source_requirement": "textbook_required",
            "expected_section_ids": [],
            "expected_primary_object_ids": ["object-1"],
            "acceptable_object_ids": [],
            "forbidden_object_ids": [],
            "max_primary": 1,
            "expected_mode": "exact_reference",
            "expected_status": "resolved",
            "relation_type": None,
            "relation_direction": None,
            "expected_dependency_ids": [],
            "evidence_block_ids": ["block-1"],
            "query_style": "exact_reference",
            "target_keywords": [],
            "distractor_keywords": [],
            "banned_anchor_terms": [],
            "authoring_notes": "pending human review",
            "review_notes": None,
            "tags": ["new_sealed"],
        },
    )

    with pytest.raises(ValueError, match="approved"):
        await repository.freeze_dataset(dataset.id)
    await repository.set_case_review(case.id, "approved")
    frozen = await repository.freeze_dataset(dataset.id)

    assert frozen.status == "frozen"
    with pytest.raises(ValueError, match="draft"):
        await repository.update_case(case.id, {"review_notes": "late edit"})
    with pytest.raises(ValueError, match="draft"):
        await repository.set_case_review(case.id, "rejected")


async def test_object_registry_reuses_ids_and_links_proof(session_factory) -> None:
    book = await BookRepository(session_factory).create(
        title="Book", sha256="v2-object-book", original_pdf_path="", status="ready"
    )
    chapter = ChapterSpec(f"{book.id}-ch01", 1, "Chapter", 1, 1)
    section = SectionSpec("section-1", chapter.chapter_id, 1, "Foundations", 1, 1)
    await ChapterRepository(session_factory).replace_for_book(book.id, [chapter])
    await SectionRepository(session_factory).replace_for_book(book.id, [section])
    sections = await SectionRepository(session_factory).list_by_book(book.id)
    blocks = [
        _block("theorem", 1, BlockType.THEOREM, "Theorem 1.1. Main statement.", label="Theorem 1.1"),
        _block("proof", 2, BlockType.PROOF, "Proof. Apply the definition. QED."),
        _block("example", 3, BlockType.EXAMPLE, "Example 1.2. An illustration.", label="Example 1.2"),
    ]
    blocks = [value.model_copy(update={"book_id": book.id}) for value in blocks]
    objects = TextbookObjectRepository(session_factory)
    registry = TextbookObjectRegistryService(
        objects=objects,
        terms=MathTermRepository(session_factory),
        quality_reports=TermQualityReportRepository(session_factory),
        books=BookRepository(session_factory),
        parser_version="v2.0.1",
    )
    first, quality = await registry.rebuild(book_id=book.id, blocks=blocks, sections=sections)
    second, _ = await registry.rebuild(book_id=book.id, blocks=blocks, sections=sections)

    assert quality == "pass"
    assert [value.id for value in first] == [value.id for value in second]
    theorem = next(value for value in first if value.object_type == "theorem")
    assert theorem.proof_block_ids == ["proof"]
    assert theorem.section_id == "section-1"

    relation_repo = TextbookRelationRepository(session_factory)
    count = await TextbookRelationService(objects=objects, relations=relation_repo).rebuild(
        book_id=book.id, blocks=blocks
    )
    assert count >= 1
    proof = next(value for value in first if value.object_type == "proof")
    relations = await relation_repo.dependencies([proof.id])
    assert any(value.relation_type == "proves" and value.target_object_id == theorem.id for value in relations)


def test_relation_label_match_requires_complete_number() -> None:
    assert _contains_label_reference("By Theorem 1.1, the claim follows.", "Theorem 1.1")
    assert not _contains_label_reference("By Theorem 1.10, the claim follows.", "Theorem 1.1")


def test_priority_fusion_protects_exact_reference() -> None:
    request = build_search_request(
        session_id="session",
        book_id="book",
        chapter_id=None,
        user_message="Locate Theorem 1.1",
        focus_ref=None,
        target_reference="Theorem 1.1",
        source_requirement="exact_passage_required",
    )
    ranked = rerank_candidates(
        [
            SourceCandidate(
                source_id="semantic",
                source_type=SourceType.SEMANTIC,
                score=500,
                confidence="medium",
            ),
            SourceCandidate(
                source_id="exact",
                source_type=SourceType.EXACT_LABEL,
                score=1,
                confidence="high",
            ),
        ],
        request,
        limit=2,
    )
    assert ranked[0].source_id == "exact"
    assert ranked[0].priority_tier.value == "protected"


def test_projected_working_set_does_not_claim_learning() -> None:
    state = CurrentLearningState(book_id="book")
    obj = ContextObject(
        source_id="object:o1",
        object_id="o1",
        source_type=SourceType.EXACT_LABEL,
        object_type="theorem",
        label="Theorem 1.1",
        text="statement",
    )
    projected = WorkingSetService.project_from_objects(state=state, objects=[obj])
    assert projected.focus_object_id == "o1"
    assert projected.active_knowledge_points == []
    assert projected.mastery == {}
    assert projected.working_set[0].event_state.value == "injected"


async def test_draft_dataset_has_requested_size_and_pending_review(session_factory) -> None:
    book = await BookRepository(session_factory).create(
        title="Book", sha256="v2-eval-book", original_pdf_path="", status="ready"
    )
    objects = TextbookObjectRepository(session_factory)
    await objects.sync(
        book.id,
        [
            {
                "section_id": "s1",
                "alignment_key": f"theorem:{index}",
                "source_block_ids": [f"b{index}"],
                "object_type": "theorem",
                "canonical_label": f"Theorem 1.{index}",
                "display_name": f"Result {index}",
                "heading_path": ["Section"],
                "page_start": index,
                "page_end": index,
                "statement_block_ids": [f"b{index}"],
                "proof_block_ids": [],
                "body_block_ids": [f"b{index}"],
                "content_hash": f"{index:064x}",
                "structure_version": "v1",
                "parser_version": "v2.0.1",
                "confidence": 1.0,
                "status": "active",
                "superseded_by": None,
            }
            for index in range(1, 30)
        ],
    )
    service = RetrievalEvaluationService(
        evaluations=RetrievalEvaluationRepository(session_factory),
        objects=objects,
    )
    cases = await service.create_draft_dataset(
        name="development-book",
        split="development",
        book_id=book.id,
        count=24,
        book_language="en",
    )
    assert len(cases) == 24
    assert all(value.review_status == "pending" for value in cases)
    assert any(value.expected_status == "unresolved" for value in cases)


class _EmbeddingProvider:
    async def embed(self, texts):
        return EmbeddingResult(
            vectors=tuple((1.0, 0.0) for _ in texts),
            model="test-model",
            usage={},
            dimensions=2,
        )


async def test_embedding_manifest_activates_only_complete_version(session_factory) -> None:
    book = await BookRepository(session_factory).create(
        title="Book", sha256="v2-embedding-book", original_pdf_path="", status="ready"
    )
    blocks = [
        _block("a", 1, BlockType.THEOREM, "alpha", label="Theorem 1.1").model_copy(update={"book_id": book.id}),
        _block("b", 2, BlockType.EXAMPLE, "beta", label="Example 1.2").model_copy(update={"book_id": book.id}),
    ]
    manifests = IndexManifestRepository(session_factory)
    service = EmbeddingIndexService(
        provider=_EmbeddingProvider(),
        repository=DocumentEmbeddingRepository(session_factory),
        model="test-model",
        dimensions=2,
        instruction="instruction",
        batch_size=1,
        manifests=manifests,
    )
    assert await service.index_book(book_id=book.id, blocks=blocks) == 2
    active = await manifests.active(book.id, "embedding")
    assert active is not None
    assert active.status == "ready"
    assert active.actual_count == active.expected_count == 2


def test_paired_bootstrap_and_literal_scan(tmp_path) -> None:
    result = paired_bootstrap({"a": 0.0, "b": 0.5}, {"a": 1.0, "b": 0.5}, iterations=200)
    assert result["estimate"] == 0.5

    source = tmp_path / "production.py"
    source.write_text('QUERY = "Locate Theorem 1.1 in the textbook"', encoding="utf-8")

    class _Case:
        id = "case"
        user_message = "Locate Theorem 1.1 in the textbook"

    assert scan_query_literals([_Case()], roots=[tmp_path]) == [
        {"case_id": "case", "path": str(source), "kind": "query_literal"}
    ]
