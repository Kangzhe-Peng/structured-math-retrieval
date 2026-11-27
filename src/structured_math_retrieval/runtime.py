"""Headless async retrieval composition root. No AppRuntime or background UI loop."""

from __future__ import annotations

from typing import Any

from structured_math_retrieval.config import Settings
from structured_math_retrieval.db.engine import create_app_engine, create_session_factory, init_database
from structured_math_retrieval.db.repositories.chapters import SectionRepository
from structured_math_retrieval.db.repositories.document_blocks import DocumentBlockRepository
from structured_math_retrieval.db.repositories.embeddings import DocumentEmbeddingRepository
from structured_math_retrieval.db.repositories.math_terms import MathTermRepository
from structured_math_retrieval.db.repositories.textbook_v2 import (
    IndexManifestRepository,
    RetrievalEvaluationRepository,
    TextbookObjectEventRepository,
    TextbookObjectRepository,
    TextbookRelationRepository,
)
from structured_math_retrieval.providers.embedding.client import SiliconFlowEmbeddingClient
from structured_math_retrieval.providers.offline import OfflineEmbedding, OfflineNetworkError
from structured_math_retrieval.providers.planner import JsonPlannerProvider
from structured_math_retrieval.providers.reranking import SiliconFlowRerankerClient
from structured_math_retrieval.retrieval.query import RETRIEVAL_INSTRUCTION
from structured_math_retrieval.services.book_service import BookService
from structured_math_retrieval.services.embedding_index_service import EmbeddingIndexService
from structured_math_retrieval.textbook_search.eval_runner import aggregate_metrics
from structured_math_retrieval.textbook_search.evaluation import RetrievalEvaluationService
from structured_math_retrieval.textbook_search.models import (
    CurrentLearningState,
    RetrievalProfile,
    SearchContext,
    TextbookSearchRequest,
)
from structured_math_retrieval.textbook_search.query_planner import TextbookQueryCoordinator
from structured_math_retrieval.textbook_search.service import TextbookSearchService
from structured_math_retrieval.textbook_search.working_set import WorkingSetService


def without_explicit_types(request: TextbookSearchRequest) -> TextbookSearchRequest:
    plan = request.retrieval_plan_v3
    if plan is None:
        raise ValueError("v3 plan required")
    return request.model_copy(
        update={
            "object_types": [],
            "retrieval_plan_v3": plan.model_copy(
                update={
                    "target_object_types": [],
                    "required_constraints": [v for v in plan.required_constraints if not v.startswith("object_type:")],
                }
            ),
        }
    )


class UntypedCoordinator(TextbookQueryCoordinator):
    async def coordinate_v3(self, **kwargs: Any) -> TextbookSearchRequest:
        return without_explicit_types(await super().coordinate_v3(**kwargs))


class RetrievalRuntime:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.engine = create_app_engine(settings=settings)
        self.sessions = create_session_factory(self.engine)
        self.offline_embedding = OfflineEmbedding()
        self.planner = (
            JsonPlannerProvider(settings) if settings.network_mode == "online" and settings.llm_api_key else None
        )
        self.books = BookService(settings, self.sessions)
        self.manifests = IndexManifestRepository(self.sessions)
        self.objects = TextbookObjectRepository(self.sessions)
        self.evaluations = RetrievalEvaluationRepository(self.sessions)
        self.blocks = DocumentBlockRepository(self.sessions)
        self.embeddings = EmbeddingIndexService(
            provider=SiliconFlowEmbeddingClient(settings)
            if settings.network_mode == "online" and settings.has_siliconflow_api_key
            else self.offline_embedding,
            repository=DocumentEmbeddingRepository(self.sessions),
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            instruction=RETRIEVAL_INSTRUCTION,
            batch_size=settings.embedding_batch_size,
            manifests=self.manifests,
        )
        coordinator_class = TextbookQueryCoordinator if settings.object_type_constraints else UntypedCoordinator
        self.search_service = TextbookSearchService(
            books=self.books,
            blocks=self.blocks,
            working_set=WorkingSetService(),
            embeddings=self.embeddings,
            terms=MathTermRepository(self.sessions),
            sections=SectionRepository(self.sessions),
            coordinator=coordinator_class(triage_provider=self.planner, planner_provider=self.planner),
            objects=self.objects,
            relations=TextbookRelationRepository(self.sessions),
            manifests=self.manifests,
            evaluations=self.evaluations,
            events=TextbookObjectEventRepository(self.sessions),
            threshold_version="v2.0.1",
            object_registry_enabled=True,
            semantic_fusion_enabled=True,
            relation_expansion_enabled=True,
            reranker_provider=None,
            dedicated_reranker=SiliconFlowRerankerClient(settings)
            if settings.selector_mode == "live"
            and settings.network_mode == "online"
            and settings.has_siliconflow_api_key
            else None,
        )
        self.metrics = RetrievalEvaluationService(evaluations=self.evaluations, objects=self.objects)
        if settings.selector_mode == "recorded":
            from structured_math_retrieval.providers.recorded import RecordedSelector

            self.search_service._dedicated_reranker = RecordedSelector(
                settings.app_db_path, settings.evidence_dir / "historical-final-runs.jsonl"
            )

    async def __aenter__(self) -> RetrievalRuntime:
        if self.settings.app_db_path.is_file():
            from structured_math_retrieval.artifacts import readonly_db

            with readonly_db(self.settings.app_db_path) as connection:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                version = connection.execute("PRAGMA user_version").fetchone()[0]
            forbidden = tables & {"study_sessions", "conversation_messages", "codex_threads", "tutor_evaluation_runs"}
            if forbidden or version not in (0, 1) or (tables and "books" not in tables):
                await self.engine.dispose()
                raise ValueError("Not a supported retrieval-only database; refusing to alter it")
        self.settings.ensure_directories()
        await init_database(self.engine)
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.engine.dispose()
        if self.planner is not None:
            await self.planner.close()
        selector = self.search_service._dedicated_reranker
        if isinstance(selector, SiliconFlowRerankerClient):
            await selector._client.aclose()

    async def search(
        self,
        *,
        book_id: str,
        query: str,
        profile: str | None = None,
        chapter_id: str | None = None,
        focus_ref: str | None = None,
        source_requirement: str = "textbook_required",
    ) -> SearchContext:
        selected_profile = profile or self.settings.retrieval_profile
        if (
            selected_profile == "v3"
            and self.settings.selector_mode == "live"
            and not self.settings.has_siliconflow_api_key
        ):
            raise ValueError("Live v3 selector requires SILICONFLOW_API_KEY")
        if await self.books.get_book(book_id) is None:
            raise ValueError("Textbook not found")
        before = self.offline_embedding.calls
        result = await self.search_service.search(
            session_id="cli:stateless",
            book_id=book_id,
            chapter_id=chapter_id,
            user_message=query,
            focus_ref=focus_ref,
            target_reference=focus_ref,
            source_requirement=source_requirement,
            initial_learning_state=CurrentLearningState(book_id=book_id, chapter_id=chapter_id),
            persist_working_set=False,
            retrieval_profile=RetrievalProfile(profile or self.settings.retrieval_profile),
            force_object_registry=True,
        )
        if self.offline_embedding.calls != before:
            raise OfflineNetworkError(
                "Offline semantic query cache miss; no fallback result is reported as a successful semantic search"
            )
        return result

    async def dataset(self, value: str) -> Any:
        row = await self.evaluations.get_dataset(value) or await self.evaluations.get_dataset_by_name(value)
        if row is None:
            raise ValueError(f"Dataset not found: {value}")
        return row

    async def validate_dataset(self, value: str, profile: str) -> tuple[Any, list[Any]]:
        dataset = await self.dataset(value)
        if dataset.status == "invalidated":
            raise ValueError("Invalidated dataset cannot be evaluated")
        if dataset.split == "sealed" and dataset.status != "frozen":
            raise ValueError("Independent dataset requires human approval and freezing before any run or prewarm")
        cases = await self.evaluations.list_cases(dataset.id)
        if dataset.split == "sealed":
            from structured_math_retrieval.integrity import verify_independent_protocol

            verify_independent_protocol(self.settings, dataset.id, profile)
        if dataset.split == "sealed" and any(c.review_status != "approved" for c in cases):
            raise ValueError("Every independent case must be human-approved")
        approved = [c for c in cases if c.review_status == "approved"]
        if not approved:
            raise ValueError("Dataset has no approved cases")
        if profile in {"v3", "semantic_only"}:
            for book_id in dataset.book_ids:
                manifest = await self.manifests.active(book_id, "embedding")
                if manifest is None or manifest.expected_count != manifest.actual_count:
                    raise ValueError("Ready, complete embedding manifest required for semantic evaluation")
        return dataset, approved

    async def evaluate(self, value: str, *, profile: str = "v3") -> dict[str, Any]:
        dataset, cases = await self.validate_dataset(value, profile)
        rows = []
        diagnostics = {}
        payloads = {}
        for case in cases:
            context = await self.search(
                book_id=case.book_id,
                query=case.user_message,
                profile=profile,
                chapter_id=case.chapter_id,
                focus_ref=case.focus_ref,
                source_requirement=case.source_requirement,
            )
            metrics = self.metrics.metrics(case, context)
            payload = context_payload(context)
            if context.retrieval_run_id:
                await self.evaluations.annotate_run(
                    context.retrieval_run_id,
                    dataset_id=dataset.id,
                    case_id=case.id,
                    metrics=metrics,
                    result_payload=payload,
                )
            rows.append((case, metrics))
            payloads[case.id] = payload
            semantic_value = context.trace_summary.get("semantic_search", {})
            semantic = semantic_value if isinstance(semantic_value, dict) else {}
            selector_value = context.trace_summary.get("dedicated_reranker", {})
            selector = selector_value if isinstance(selector_value, dict) else {}
            diagnostics[case.id] = {
                "ordinal": case.ordinal,
                "latency_ms": context.trace_summary.get("latency_ms", 0),
                "query_cache_hits": semantic.get("query_cache_hits", 0),
                "query_cache_misses": semantic.get("query_cache_misses", 0),
                "dedicated_reranker_triggered": selector.get("triggered", False),
                "dedicated_reranker_used": selector.get("used", False),
                "dedicated_reranker_latency_ms": selector.get("latency_ms", 0),
                "stage_ms": context.trace_summary.get("stage_ms", {}),
            }
        return {
            "dataset_id": dataset.id,
            "name": dataset.name,
            "split": dataset.split,
            "retrieval_profile": profile,
            "case_metrics": {c.id: m for c, m in rows},
            "case_diagnostics": diagnostics,
            "case_payloads": payloads,
            **aggregate_metrics(rows),
        }


def context_payload(context: SearchContext) -> dict[str, Any]:
    return {
        "retrieval_profile": context.retrieval_profile.value,
        "retrieval_mode": context.request.retrieval_mode.value,
        "lexical_terms": list(context.request.lexical_terms),
        "semantic_query": context.request.semantic_query,
        "planner_used": context.request.planner_used,
        "triage_used": context.request.triage_used,
        "keyword_ai_used": context.request.keyword_ai_used,
        "resolution_status": context.resolution_status.value,
        "index_state": context.index_state.value,
        "warnings": list(context.warnings),
        "rendered_context": context.rendered_context,
        "primary_objects": [v.model_dump(mode="json") for v in context.primary_objects],
        "dependencies": [v.model_dump(mode="json") for v in context.supporting_dependencies],
        "candidates": [v.model_dump(mode="json") for v in context.available_candidates],
        "trace_summary": context.trace_summary,
        "index_versions": context.index_versions,
    }
