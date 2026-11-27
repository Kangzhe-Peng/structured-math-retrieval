"""Evidence-calibrated object retrieval, dependency expansion and trace persistence."""

from __future__ import annotations

import json
import logging
import time
from hashlib import sha256

from structured_math_retrieval.db.repositories.chapters import SectionRepository
from structured_math_retrieval.db.repositories.document_blocks import DocumentBlockRepository
from structured_math_retrieval.db.repositories.math_terms import MathTermRepository
from structured_math_retrieval.db.repositories.textbook_v2 import (
    IndexManifestRepository,
    RetrievalEvaluationRepository,
    TextbookObjectEventRepository,
    TextbookObjectRepository,
    TextbookRelationRepository,
)
from structured_math_retrieval.db.schema import TextbookObject
from structured_math_retrieval.models.document import DocumentBlock
from structured_math_retrieval.providers.base import GenerateRequest, Provider
from structured_math_retrieval.providers.reranking import RerankProvider
from structured_math_retrieval.retrieval.query import prepare_retrieval_query
from structured_math_retrieval.services.book_service import BookService
from structured_math_retrieval.services.embedding_index_service import EmbeddingIndexService, SemanticChunkHit
from structured_math_retrieval.textbook_search.hydrator import SelectiveHydrator, render_context
from structured_math_retrieval.textbook_search.models import (
    ContextNeed,
    ContextObject,
    CurrentLearningState,
    IndexState,
    ListwiseRerankOutput,
    ObjectRole,
    ResolutionStatus,
    RetrievalEventType,
    RetrievalMode,
    RetrievalProfile,
    SearchContext,
    SemanticQuery,
    SourceCandidate,
    SourceType,
    TextbookSearchRequest,
)
from structured_math_retrieval.textbook_search.policy import policy_for, policy_for_v3
from structured_math_retrieval.textbook_search.query_planner import TextbookQueryCoordinator, build_search_request
from structured_math_retrieval.textbook_search.ranker import (
    rerank_candidates,
    rerank_candidates_v3,
    select_primary,
    select_primary_v3,
    threshold_for,
)
from structured_math_retrieval.textbook_search.working_set import WorkingSetService

logger = logging.getLogger(__name__)


def _compact(value: str) -> str:

    return "".join(char.lower() for char in value if char.isalnum() or "\u3400" <= char <= "\u9fff")


class TextbookSearchService:
    def __init__(
        self,
        *,
        books: BookService,
        blocks: DocumentBlockRepository,
        working_set: WorkingSetService,
        embeddings: EmbeddingIndexService | None = None,
        terms: MathTermRepository | None = None,
        sections: SectionRepository | None = None,
        coordinator: TextbookQueryCoordinator | None = None,
        objects: TextbookObjectRepository | None = None,
        relations: TextbookRelationRepository | None = None,
        manifests: IndexManifestRepository | None = None,
        evaluations: RetrievalEvaluationRepository | None = None,
        events: TextbookObjectEventRepository | None = None,
        threshold_version: str = "v1.5",
        object_registry_enabled: bool = True,
        semantic_fusion_enabled: bool = True,
        relation_expansion_enabled: bool = True,
        reranker_provider: Provider | None = None,
        dedicated_reranker: RerankProvider | None = None,
    ) -> None:

        self._books = books

        self._blocks = blocks

        self._working_set = working_set

        self._embeddings = embeddings

        self._terms = terms

        self._sections = sections

        self._coordinator = coordinator or TextbookQueryCoordinator()

        self._objects = objects

        self._relations = relations

        self._manifests = manifests

        self._evaluations = evaluations

        self._events = events

        self._threshold_version = threshold_version

        self._object_registry_enabled = object_registry_enabled

        self._semantic_fusion_enabled = semantic_fusion_enabled

        self._relation_expansion_enabled = relation_expansion_enabled

        self._reranker_provider = reranker_provider

        self._dedicated_reranker = dedicated_reranker

        self._hydrator = SelectiveHydrator(blocks, objects=objects)

    async def search(
        self,
        *,
        session_id: str,
        book_id: str,
        chapter_id: str | None,
        user_message: str,
        focus_ref: str | None,
        target_reference: str | None,
        source_requirement: str,
        initial_learning_state: CurrentLearningState | None = None,
        persist_working_set: bool = True,
        retrieval_profile: RetrievalProfile = RetrievalProfile.DEFAULT,
        force_object_registry: bool = False,
        semantic_hits_override: list[SemanticChunkHit] | None = None,
        ai_fts_request_override: TextbookSearchRequest | None = None,
    ) -> SearchContext:

        started = time.perf_counter()

        stage_ms: dict[str, float] = {}

        semantic_stats: dict[str, object] = {}

        semantic_only = retrieval_profile is RetrievalProfile.SEMANTIC_ONLY

        ai_fts = retrieval_profile in {RetrievalProfile.AI_FTS, RetrievalProfile.LEXICAL}
        lexical_only = retrieval_profile is RetrievalProfile.LEXICAL

        v3_profile = retrieval_profile is RetrievalProfile.V3

        threshold_version = "v3.0-dev-multilingual-object-r2" if v3_profile else self._threshold_version

        isolated_profile = semantic_only or (ai_fts and not lexical_only)

        state = initial_learning_state or await self._working_set.get_or_create(
            session_id=session_id, book_id=book_id, chapter_id=chapter_id
        )

        request = build_search_request(
            session_id=session_id,
            book_id=book_id,
            chapter_id=chapter_id,
            user_message=user_message,
            focus_ref=focus_ref,
            target_reference=target_reference,
            source_requirement=source_requirement,
            working_focus_label=state.focus_label,
        )

        book = await self._books.get_book(book_id)

        term_matches = []

        if ai_fts:
            if lexical_only:
                term_matches = await self._terms.match(book_id, user_message) if self._terms is not None else []
                terms = [term.canonical_term for term in term_matches]
                request = request.model_copy(
                    update={
                        "book_language": book.language if book is not None else "unknown",
                        "matched_terms": terms,
                        "lexical_terms": list(
                            dict.fromkeys([*request.target_references, *terms, *request.lexical_terms])
                        ),
                        "planner_used": False,
                        "keyword_ai_used": False,
                        "reason_codes": [*request.reason_codes, "deterministic_lexical_only"],
                    }
                )
            elif ai_fts_request_override is not None:
                if ai_fts_request_override.book_id != book_id or ai_fts_request_override.user_message != user_message:
                    raise ValueError("AI + FTS prepared request identity mismatch")

                request = ai_fts_request_override

            else:
                request = await self.prepare_ai_fts_request(
                    session_id=session_id,
                    book_id=book_id,
                    chapter_id=chapter_id,
                    user_message=user_message,
                    focus_ref=focus_ref,
                    target_reference=target_reference,
                    source_requirement=source_requirement,
                    working_focus_label=state.focus_label,
                )

        elif semantic_only:
            request = request.model_copy(update={"book_language": book.language if book is not None else "unknown"})

        elif v3_profile:
            term_matches = await self._terms.match(book_id, user_message) if self._terms is not None else []

            request = await self._coordinator.coordinate_v3(
                request=request,
                book_language=book.language if book is not None else "unknown",
                term_matches=term_matches,
            )

        else:
            term_matches = await self._terms.match(book_id, user_message) if self._terms is not None else []

            request = await self._coordinator.coordinate(
                request=request,
                book_language=book.language if book is not None else "unknown",
                term_matches=term_matches,
                outline=await self._outline(book_id),
            )

        stage_ms["planning"] = (time.perf_counter() - started) * 1000.0

        policy = policy_for_v3(request.retrieval_mode) if v3_profile else policy_for(request.retrieval_mode)

        if not request.should_retrieve:
            return SearchContext(
                request=request,
                policy=policy,
                resolution_status=ResolutionStatus.NOT_REQUESTED,
                retrieval_profile=retrieval_profile,
                threshold_version=threshold_version,
                learning_state=state,
            )

        warnings: list[str] = []

        candidates: list[SourceCandidate] = []

        anchor_order: int | None = None

        for quote_index, quote in enumerate(request.user_quotes if not isolated_profile else []):
            candidates.append(
                SourceCandidate(
                    source_id=f"quote:{quote_index}",
                    source_type=SourceType.USER_QUOTE,
                    preview=quote,
                    confidence="high",
                )
            )

        for ref_index, reference in enumerate(request.target_references if not isolated_profile else []):
            normalized = reference.rsplit("-", 1)[0] if reference[-2:-1] == "-" else reference

            located = await self._books.locate(book_id, label=normalized)

            if located.count == 0:
                located = await self._books.locate(book_id, heading=normalized)

            if located.count > 1:
                warnings.append(f"引用 {reference} 命中多个对象，已按结构顺序排序。")

            for located_block in located.blocks[: policy.candidate_k.maximum]:
                anchor_order = anchor_order if anchor_order is not None else located_block.order_index

                candidates.append(self._block_candidate(located_block, SourceType.EXACT_LABEL, 100.0 - ref_index))

        term_heading_anchors: set[str] = set()

        if term_matches and not isolated_profile:
            evidence_ids = list(
                dict.fromkeys(block_id for term in term_matches for block_id in (term.evidence_block_ids or []))
            )

            evidence_frequency = {
                block_id: sum(block_id in (term.evidence_block_ids or []) for term in term_matches)
                for block_id in evidence_ids
            }

            evidence_blocks = await self._blocks.get_many(evidence_ids)

            definition_ids = {term.definition_block_id for term in term_matches if term.definition_block_id}

            definition_headings = {
                block.heading_path[-1] for block in evidence_blocks if block.id in definition_ids and block.heading_path
            }

            term_heading_anchors = (
                definition_headings
                if len(term_matches) == 1
                else {
                    block.text.strip() if block.block_type.value == "heading" else block.heading_path[-1]
                    for block in evidence_blocks
                    if block.heading_path or block.block_type.value == "heading"
                }
            )

            relation_target = request.user_message

            for marker in ("推出", "推导出", "imply", "derive"):
                if marker in relation_target:
                    relation_target = relation_target.split(marker, 1)[1]

                    break

            compact_target = _compact(relation_target)

            for rank, term_block in enumerate(evidence_blocks):
                anchor_order = anchor_order if anchor_order is not None else term_block.order_index

                is_definition = term_block.id in definition_ids

                target_definition = any(
                    term.definition_block_id == term_block.id and _compact(term.canonical_term) in compact_target
                    for term in term_matches
                )

                candidates.append(
                    self._block_candidate(
                        term_block,
                        SourceType.TERM_DICTIONARY,
                        50.0
                        + 80.0 * (evidence_frequency[term_block.id] - 1)
                        + 70.0 * is_definition
                        + 70.0 * target_definition
                        - rank / 10,
                    )
                )

        if self._sections is not None and not isolated_profile:
            for section_id in request.anchored_section_ids:
                section = await self._sections.get(section_id)

                if section is None:
                    continue

                section_blocks = await self._blocks.list_for_section(
                    book_id,
                    title=section.title,
                    start_page=section.start_page or 1,
                    end_page=section.end_page or section.start_page or 1,
                )

                if term_heading_anchors:
                    local = [
                        block
                        for block in section_blocks
                        if block.heading_path and block.heading_path[-1] in term_heading_anchors
                    ]

                    section_blocks = local or section_blocks

                for rank, section_block in enumerate(section_blocks[: policy.candidate_k.maximum]):
                    candidate = self._block_candidate(section_block, SourceType.STRUCTURE, 35.0 - rank / 20)

                    candidates.append(candidate.model_copy(update={"reasons": ["anchored_structure", section_id]}))

        if request.lexical_terms and not semantic_only:
            lexical_limit = policy.candidate_k.maximum * (4 if policy.primary_object_types else 1)

            hits = await self._books.search_terms(book_id, request.lexical_terms, limit=lexical_limit)

            hit_blocks = {block.id: block for block in await self._blocks.get_many([hit.block_id for hit in hits])}

            eligible = [
                hit_blocks[hit.block_id]
                for hit in hits
                if hit.block_id in hit_blocks
                and (
                    not policy.primary_object_types
                    or hit_blocks[hit.block_id].block_type.value in policy.primary_object_types
                )
            ]

            for rank, hit_block in enumerate(eligible):
                anchor_order = anchor_order if anchor_order is not None else hit_block.order_index

                candidates.append(self._block_candidate(hit_block, SourceType.FTS, 20.0 - rank))

        if (
            policy.primary_object_types
            and anchor_order is not None
            and not request.anchored_section_ids
            and not isolated_profile
        ):
            structured = await self._blocks.list_by_types(
                book_id,
                policy.primary_object_types,
                limit=policy.candidate_k.maximum,
                around_order=anchor_order,
            )

            for rank, structured_block in enumerate(structured):
                candidate = self._block_candidate(structured_block, SourceType.STRUCTURE, 10.0 - rank / 10)

                candidates.append(candidate.model_copy(update={"reasons": ["anchored_structure"]}))

        index_state = IndexState.NOT_CONFIGURED

        semantic_enabled = self._semantic_fusion_enabled or semantic_only or v3_profile

        if self._embeddings is not None and not ai_fts and semantic_enabled:
            try:
                indexed = True if semantic_hits_override is not None else await self._embeddings.is_indexed(book_id)

                index_state = IndexState.READY if indexed else IndexState.MISSING

                if indexed and (request.retrieval_mode.value != "exact_reference" or not candidates):
                    query_specs: list[SemanticQuery | None] = list(
                        request.retrieval_plan_v3.semantic_queries
                        if v3_profile and request.retrieval_plan_v3 is not None
                        else []
                    )

                    if not query_specs:
                        query_specs = [None]

                    batch_hits: list[list[SemanticChunkHit]] = []

                    if semantic_hits_override is not None:
                        batch_hits.append(semantic_hits_override)

                    remaining_specs = query_specs[1:] if semantic_hits_override is not None else query_specs

                    if remaining_specs:
                        prepared_queries = [
                            prepare_retrieval_query(
                                query_spec.text if query_spec is not None else request.semantic_query
                            )
                            for query_spec in remaining_specs
                        ]

                        detailed_search = getattr(self._embeddings, "search_many_with_stats", None)

                        if detailed_search is not None:
                            batch = await detailed_search(
                                book_id=book_id,
                                prepared_queries=prepared_queries,
                                top_k=policy.candidate_k.maximum,
                            )

                            batch_hits.extend(batch.hits)

                            semantic_stats = {
                                "query_count": batch.stats.query_count,
                                "query_cache_hits": batch.stats.query_cache_hits,
                                "query_cache_misses": batch.stats.query_cache_misses,
                                "matrix_cache_hit": batch.stats.matrix_cache_hit,
                                "repository_ms": round(batch.stats.repository_ms, 3),
                                "remote_embedding_ms": round(batch.stats.remote_embedding_ms, 3),
                                "matrix_build_ms": round(batch.stats.matrix_build_ms, 3),
                                "scoring_ms": round(batch.stats.scoring_ms, 3),
                            }

                        else:
                            for prepared_query in prepared_queries:
                                batch_hits.append(
                                    await self._embeddings.search(
                                        book_id=book_id,
                                        prepared_query=prepared_query,
                                        top_k=policy.candidate_k.maximum,
                                    )
                                )

                    for query_index, (query_spec, semantic_hits) in enumerate(
                        zip(query_specs, batch_hits, strict=True)
                    ):
                        for rank, semantic_hit in enumerate(semantic_hits[: policy.candidate_k.maximum], 1):
                            chunk = semantic_hit.chunk

                            allowed_types = [] if v3_profile else policy.primary_object_types

                            if allowed_types and chunk.block_type.value not in allowed_types:
                                continue

                            weighted_score = semantic_hit.score * 50.0 * (query_spec.weight if query_spec else 1.0)

                            role = query_spec.role.value if query_spec is not None else "direct_match"

                            candidates.append(
                                SourceCandidate(
                                    source_id=f"chunk:{chunk.id}:q{query_index}",
                                    chunk_id=chunk.id,
                                    block_id=chunk.block_ids[0],
                                    source_type=SourceType.SEMANTIC,
                                    object_type=chunk.block_type.value,
                                    label=chunk.label,
                                    page_start=chunk.page_start,
                                    heading_path=chunk.heading_path,
                                    score=weighted_score,
                                    preview=chunk.text,
                                    reasons=["semantic_similarity", f"query_role:{role}"],
                                    confidence="medium" if semantic_hit.score >= 0.45 else "low",
                                    channel_rank=rank,
                                    query_role_scores={role: weighted_score},
                                )
                            )

            except Exception:
                logger.exception("教材语义检索失败: book=%s", book_id)

                index_state = IndexState.FAILED

                warnings.append(
                    "semantic-only 检索失败，本轮不会回退到 FTS。"
                    if semantic_only
                    else "语义索引查询失败，本轮已回退到精确定位/全文检索。"
                )

        elif self._embeddings is not None and not ai_fts:
            index_state = IndexState.MISSING

        candidates = await self._decorate_objects(
            book_id,
            candidates,
            enabled=self._object_registry_enabled or semantic_only or v3_profile or force_object_registry,
        )

        stage_ms["candidate_generation"] = (time.perf_counter() - started) * 1000.0 - stage_ms["planning"]

        rerank_started = time.perf_counter()

        if v3_profile:
            candidate_pool = rerank_candidates_v3(candidates, request, limit=policy.candidate_k.maximum)

            candidate_pool, dedicated_reranker_trace = await self._maybe_dedicated_rerank(candidate_pool, request)

            candidate_pool, llm_reranker_used = await self._maybe_llm_rerank(candidate_pool, request)

            reranked = candidate_pool[: policy.rerank_k.maximum]

            selection = select_primary_v3(reranked, request, limit=policy.active_k.maximum)

            selected = selection.selected

        else:
            dedicated_reranker_trace = {"triggered": False, "used": False}

            llm_reranker_used = False

            candidate_pool = rerank_candidates(candidates, request, limit=policy.candidate_k.maximum)

            reranked = candidate_pool[: policy.rerank_k.maximum]

            selected = select_primary(
                reranked,
                allowed_types=policy.primary_object_types,
                limit=policy.active_k.maximum,
                mode=request.retrieval_mode,
            )

            selection = None

        stage_ms["rerank_and_selection"] = (time.perf_counter() - rerank_started) * 1000.0

        hydration_started = time.perf_counter()

        primary = await self._hydrator.hydrate(selected, role=ObjectRole.PRIMARY)

        dependencies = (
            []
            if isolated_profile
            else await self._load_dependencies(primary, policy.dependency_compact_k, force=v3_profile)
        )

        stage_ms["hydration_and_dependencies"] = (time.perf_counter() - hydration_started) * 1000.0

        active_objects = [*primary, *dependencies]

        updated_state = (
            await self._working_set.update_from_objects(session_id=session_id, state=state, objects=active_objects)
            if persist_working_set
            else self._working_set.project_from_objects(state=state, objects=active_objects)
        )

        if selection is not None:
            resolution = selection.status

            if resolution is ResolutionStatus.AMBIGUOUS:
                warnings.append("候选分差或约束覆盖不足；已保留最小上下文并标记为 ambiguous。")

            elif resolution is ResolutionStatus.UNRESOLVED:
                warnings.append("没有候选通过 v3 相关性、冲突风险与对象预算门禁。")

        elif primary:
            ambiguous = any("命中多个" in warning for warning in warnings) or _low_margin(selected)

            resolution = ResolutionStatus.AMBIGUOUS if ambiguous else ResolutionStatus.RESOLVED

        else:
            resolution = ResolutionStatus.UNRESOLVED

            warnings.append("未找到满足本轮证据、对象类型与预算约束的教材对象。")

        index_versions = await self._index_versions(book_id)

        latency_ms = int((time.perf_counter() - started) * 1000)

        run_id = await self._persist_trace(
            session_id=session_id,
            book_id=book_id,
            query=user_message,
            request_mode=request.retrieval_mode.value,
            resolution=resolution.value,
            candidates=candidate_pool,
            reranked=reranked,
            selected=selected,
            primary=primary,
            dependencies=dependencies,
            latency_ms=latency_ms,
            index_versions=index_versions,
            retrieval_profile=retrieval_profile,
            threshold_version=threshold_version,
        )

        await self._record_events(
            session_id=session_id,
            book_id=book_id,
            run_id=run_id,
            candidates=candidate_pool,
            primary=primary,
            dependencies=dependencies,
        )

        language_instruction = (
            f"[回答语言约束] 用户语言={request.user_language}；教材语言={request.book_language}。"
            "回答跟随用户语言；跨语言时首次出现教材术语须括注教材原词。\n"
        )

        return SearchContext(
            request=request,
            policy=policy,
            resolution_status=resolution,
            primary_objects=primary,
            supporting_dependencies=dependencies,
            available_candidates=reranked,
            rendered_context=language_instruction + render_context(primary, dependencies),
            index_state=index_state,
            warnings=warnings,
            candidate_count=len(candidate_pool),
            rerank_count=len(reranked),
            active_count=len(primary),
            primary_count=len(primary),
            dependency_count=len(dependencies),
            retrieval_run_id=run_id,
            retrieval_profile=retrieval_profile,
            threshold_version=threshold_version,
            index_versions=index_versions,
            trace_summary={
                "minimum_score": threshold_for(request.retrieval_mode),
                "latency_ms": latency_ms,
                "protected_candidates": sum(value.priority_tier.value == "protected" for value in candidate_pool),
                "retrieval_profile": retrieval_profile.value,
                "candidate_object_ids": [value.object_id for value in candidate_pool if value.object_id],
                "reranked_object_ids": [value.object_id for value in reranked if value.object_id],
                "selection": (
                    {
                        "stop_reason": selection.stop_reason,
                        "confidence": selection.confidence,
                        "marginal_gains": selection.marginal_gains,
                        "rejected": {
                            (value.object_id or value.source_id): value.rejection_reason for value in selection.rejected
                        },
                    }
                    if selection is not None
                    else {}
                ),
                "planner_v3": request.retrieval_plan_v3.model_dump(mode="json")
                if request.retrieval_plan_v3 is not None
                else None,
                "llm_reranker_used": llm_reranker_used,
                "dedicated_reranker": dedicated_reranker_trace,
                "stage_ms": {key: round(value, 3) for key, value in stage_ms.items()},
                "semantic_search": semantic_stats,
            },
            learning_state=updated_state,
        )

    async def prepare_ai_fts_request(
        self,
        *,
        session_id: str,
        book_id: str,
        chapter_id: str | None,
        user_message: str,
        focus_ref: str | None,
        target_reference: str | None,
        source_requirement: str,
        working_focus_label: str | None = None,
    ) -> TextbookSearchRequest:

        request = build_search_request(
            session_id=session_id,
            book_id=book_id,
            chapter_id=chapter_id,
            user_message=user_message,
            focus_ref=focus_ref,
            target_reference=target_reference,
            source_requirement=source_requirement,
            working_focus_label=working_focus_label,
        )

        book = await self._books.get_book(book_id)

        term_matches = await self._terms.match(book_id, user_message) if self._terms is not None else []

        return await self._coordinator.coordinate_ai_fts(
            request=request,
            book_language=book.language if book is not None else "unknown",
            term_matches=term_matches,
            outline=await self._outline(book_id),
        )

    async def prewarm_v3_queries(
        self,
        *,
        book_id: str,
        cases: list[dict[str, object]],
    ) -> dict[str, object]:
        """Populate query-vector and matrix caches before a timed evaluation replay."""

        if self._embeddings is None:
            raise ValueError("v3 prewarm requires an embedding index")

        book = await self._books.get_book(book_id)

        prepared_queries: list[str] = []

        for case in cases:
            user_message = str(case["user_message"])

            chapter_id = case.get("chapter_id")

            focus_ref = case.get("focus_ref")

            request = build_search_request(
                session_id="evaluation-prewarm",
                book_id=book_id,
                chapter_id=str(chapter_id) if chapter_id else None,
                user_message=user_message,
                focus_ref=str(focus_ref) if focus_ref else None,
                target_reference=str(focus_ref) if focus_ref else None,
                source_requirement=str(case.get("source_requirement") or "textbook_required"),
            )

            term_matches = await self._terms.match(book_id, user_message) if self._terms is not None else []

            request = await self._coordinator.coordinate_v3(
                request=request,
                book_language=book.language if book is not None else "unknown",
                term_matches=term_matches,
            )

            if request.retrieval_mode is RetrievalMode.EXACT_REFERENCE:
                continue

            query_specs = request.retrieval_plan_v3.semantic_queries if request.retrieval_plan_v3 else []

            prepared_queries.extend(prepare_retrieval_query(value.text) for value in query_specs)

        unique_queries = list(dict.fromkeys(prepared_queries))

        started = time.perf_counter()

        batch = await self._embeddings.search_many_with_stats(
            book_id=book_id,
            prepared_queries=unique_queries,
            top_k=1,
        )

        return {
            "book_id": book_id,
            "case_count": len(cases),
            "query_count": len(unique_queries),
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
            "query_cache_hits": batch.stats.query_cache_hits,
            "query_cache_misses": batch.stats.query_cache_misses,
            "remote_embedding_ms": round(batch.stats.remote_embedding_ms, 3),
            "matrix_cache_hit": batch.stats.matrix_cache_hit,
            "matrix_build_ms": round(batch.stats.matrix_build_ms, 3),
        }

    async def supplement(
        self,
        *,
        session_id: str,
        book_id: str,
        chapter_id: str | None,
        need: ContextNeed,
        state: CurrentLearningState,
    ) -> list[ContextObject]:

        query = " ".join(value for value in (need.term, need.reference, need.reason) if value)

        result = await self.search(
            session_id=session_id,
            book_id=book_id,
            chapter_id=chapter_id,
            user_message=query,
            focus_ref=need.reference,
            target_reference=need.reference,
            source_requirement="textbook_required",
            initial_learning_state=state,
            persist_working_set=False,
        )

        selected = result.primary_objects[:2]

        return [
            value.model_copy(
                update={
                    "role": ObjectRole.SUPPLEMENTAL,
                    "why_needed": need.reason,
                    "representation": "compact",
                }
            )
            for value in selected
        ]

    async def mark_tutor_usage(self, context: SearchContext, answer: str) -> None:

        if not context.retrieval_run_id:
            return

        used = [
            obj
            for obj in [*context.primary_objects, *context.supporting_dependencies, *context.supplemental_objects]
            if obj.object_id and obj.label and obj.label.lower() in answer.lower()
        ]

        object_ids = [obj.object_id for obj in used if obj.object_id]

        if self._evaluations is not None:
            await self._evaluations.mark_tutor_used(context.retrieval_run_id, object_ids)

        if self._events is not None:
            await self._events.append_many(
                [
                    {
                        "session_id": context.request.session_id,
                        "book_id": context.request.book_id,
                        "object_id": obj.object_id,
                        "retrieval_run_id": context.retrieval_run_id,
                        "event_type": RetrievalEventType.CITED_BY_TUTOR.value,
                        "payload": {"label": obj.label},
                    }
                    for obj in used
                ]
            )

    async def _decorate_objects(
        self, book_id: str, candidates: list[SourceCandidate], *, enabled: bool
    ) -> list[SourceCandidate]:

        if self._objects is None or not enabled:
            return candidates

        object_ids_by_block = await self._objects.object_ids_by_block(book_id)

        rows = {row.id: row for row in await self._objects.list_for_book(book_id)}

        decorated: list[SourceCandidate] = []

        for candidate in candidates:
            ids = object_ids_by_block.get(candidate.block_id or "", [])

            row = rows.get(ids[0]) if ids else None

            if row is None:
                decorated.append(candidate)

                continue

            decorated.append(
                candidate.model_copy(
                    update={
                        "object_id": row.id,
                        "object_type": row.object_type,
                        "label": row.canonical_label or candidate.label,
                        "page_start": row.page_start or candidate.page_start,
                        "heading_path": list(row.heading_path) or candidate.heading_path,
                    }
                )
            )

        return decorated

    async def _load_dependencies(
        self, primary: list[ContextObject], limit: int, *, force: bool = False
    ) -> list[ContextObject]:

        disabled = not self._relation_expansion_enabled and not force

        if disabled or self._relations is None or self._objects is None or limit < 1:
            return []

        primary_ids = [obj.object_id for obj in primary if obj.object_id]

        relations = await self._relations.dependencies(primary_ids, limit=limit * 4)

        target_ids = [value.target_object_id for value in relations if value.target_object_id not in primary_ids]

        target_rows = await self._objects.get_many(list(dict.fromkeys(target_ids))[:limit])

        relation_by_target = {value.target_object_id: value for value in relations}

        candidates = [_object_candidate(row, relation_by_target[row.id].confidence) for row in target_rows]

        why = {
            row.id: (
                f"{relation_by_target[row.id].relation_type}；证据块 "
                f"{', '.join(relation_by_target[row.id].evidence_block_ids[:3])}"
            )
            for row in target_rows
        }

        return await self._hydrator.hydrate(
            candidates,
            role=ObjectRole.DEPENDENCY,
            force_compact=True,
            why_needed=why,
        )

    async def _maybe_dedicated_rerank(
        self, candidates: list[SourceCandidate], request: TextbookSearchRequest
    ) -> tuple[list[SourceCandidate], dict[str, object]]:

        triggered = self._dedicated_reranker is not None and _needs_dedicated_rerank(candidates, request)

        trace: dict[str, object] = {
            "triggered": triggered,
            "used": False,
            "model": None,
            "latency_ms": 0.0,
            "candidate_count": 0,
            "fallback_reason": None,
        }

        if not triggered or self._dedicated_reranker is None:
            return candidates, trace

        visible = candidates[:8]

        trace["candidate_count"] = len(visible)

        compact_objects = await self._hydrator.hydrate(visible, force_compact=True)

        compact_by_id = {value.object_id: value.text for value in compact_objects if value.object_id}

        documents = [
            (
                f"Type: {candidate.object_type}; Label: {candidate.label or 'none'}; "
                f"Section: {' > '.join(candidate.heading_path)}; "
                f"Text: {compact_by_id.get(candidate.object_id or '', candidate.preview)}"
            )[:3200]
            for candidate in visible
        ]

        try:
            result = await self._dedicated_reranker.rerank(
                query=request.user_message,
                documents=documents,
            )

        except Exception as exc:
            logger.warning("Dedicated reranker failed; deterministic order retained: %s", type(exc).__name__)

            trace["fallback_reason"] = type(exc).__name__

            return candidates, trace

        relevance_by_index = {item.index: item.relevance_score for item in result.scores}

        updated: list[SourceCandidate] = []

        for index, candidate in enumerate(visible):
            relevance = relevance_by_index.get(index)

            if relevance is None:
                updated.append(candidate)

                continue

            heading_fit = _cross_language_heading_fit(request.user_message, candidate)

            adjusted_relevance = min(1.0, relevance + 0.25 * heading_fit)

            updated.append(
                candidate.model_copy(
                    update={
                        "score": 100.0 * adjusted_relevance,
                        "reranker": "qwen3_cross_language_final_selector",
                        "feature_scores": {
                            **candidate.feature_scores,
                            "dedicated_reranker_relevance": relevance,
                            "cross_language_heading_fit": heading_fit,
                            "deterministic_score_before_final_selector": candidate.score,
                        },
                        "reasons": [*candidate.reasons, "dedicated_reranker:cross_language_ambiguity"],
                    }
                )
            )

        updated.extend(candidates[len(visible) :])

        updated.sort(
            key=lambda value: (
                value.priority_tier.value != "protected",
                -value.score,
                value.page_start or 0,
                value.source_id,
            )
        )

        trace.update(
            {
                "used": True,
                "model": result.model,
                "latency_ms": round(result.latency_ms, 3),
            }
        )

        return updated, trace

    async def _maybe_llm_rerank(
        self, candidates: list[SourceCandidate], request: TextbookSearchRequest
    ) -> tuple[list[SourceCandidate], bool]:

        if self._reranker_provider is None or not _needs_llm_rerank(candidates):
            return candidates, False

        visible = candidates[:8]

        allowed_ids = {value.object_id for value in visible if value.object_id}

        compact_objects = await self._hydrator.hydrate(visible, force_compact=True)

        compact_by_id = {value.object_id: value.text for value in compact_objects if value.object_id}

        try:
            result = await self._reranker_provider.generate(
                GenerateRequest(
                    system_prompt=(
                        "你是数学教材对象重排器，不回答用户问题。只比较给定候选是否直接满足查询、约束和角色；"
                        "相邻定理、定义、证明或例题不能因主题相近而代替目标。只能输出给定 object_id，"
                        "不得改写教材事实。至少输出最相关的一个候选，最好为每个候选输出评分；每个候选只出现一次。"
                        "role_fit 只能是 primary、support、contrast、reject 之一，不能使用数字。"
                    ),
                    user_prompt=json.dumps(
                        {
                            "query": request.user_message,
                            "plan": request.retrieval_plan_v3.model_dump(mode="json")
                            if request.retrieval_plan_v3 is not None
                            else {},
                            "candidates": [
                                {
                                    "object_id": value.object_id,
                                    "object_type": value.object_type,
                                    "label": value.label,
                                    "heading_path": value.heading_path,
                                    "compact_view": compact_by_id.get(value.object_id, value.preview)[:1800],
                                    "deterministic_score": value.score,
                                }
                                for value in visible
                                if value.object_id
                            ],
                        },
                        ensure_ascii=False,
                    )[:16_000],
                    output_model=ListwiseRerankOutput,
                    temperature=0.0,
                    purpose="textbook_object_listwise_rerank",
                )
            )

        except Exception:
            logger.exception("LLM listwise reranker failed; deterministic ranking retained")

            return candidates, False

        if not isinstance(result.parsed, ListwiseRerankOutput):
            return candidates, False

        scores = {item.object_id: item for item in result.parsed.items if item.object_id in allowed_ids}

        if not scores:
            return candidates, False

        updated: list[SourceCandidate] = []

        for candidate in visible:
            item = scores.get(candidate.object_id or "")

            if item is None:
                updated.append(candidate)

                continue

            utility = (
                0.70 * item.direct_relevance
                + 0.20 * item.constraint_coverage
                - 0.25 * item.conflict_risk
                + 0.10 * min(1.0, candidate.score / 100.0)
            )

            updated.append(
                candidate.model_copy(
                    update={
                        "score": 100.0 * utility,
                        "constraint_coverage": item.constraint_coverage,
                        "role_fit": item.role_fit,
                        "conflict_risk": item.conflict_risk,
                        "reranker": "llm_listwise_v3",
                        "feature_scores": {
                            **candidate.feature_scores,
                            "llm_direct_relevance": item.direct_relevance,
                            "llm_constraint_coverage": item.constraint_coverage,
                            "llm_conflict_risk": item.conflict_risk,
                        },
                        "reasons": [*candidate.reasons, f"llm:{item.reason_code}"],
                    }
                )
            )

        updated.extend(candidates[len(visible) :])

        updated.sort(
            key=lambda value: (
                value.priority_tier.value != "protected",
                -value.score,
                value.page_start or 0,
                value.source_id,
            )
        )

        return updated, True

    async def _persist_trace(
        self,
        *,
        session_id: str,
        book_id: str,
        query: str,
        request_mode: str,
        resolution: str,
        candidates: list[SourceCandidate],
        reranked: list[SourceCandidate],
        selected: list[SourceCandidate],
        primary: list[ContextObject],
        dependencies: list[ContextObject],
        latency_ms: int,
        index_versions: dict[str, str],
        retrieval_profile: RetrievalProfile,
        threshold_version: str,
    ) -> str | None:

        if self._evaluations is None:
            return None

        selected_ids = {value.object_id for value in selected if value.object_id}

        run = await self._evaluations.create_run(
            dataset_id=None,
            case_id=None,
            session_id=session_id,
            book_id=book_id,
            query_hash=sha256(query.encode()).hexdigest(),
            retrieval_profile=retrieval_profile.value,
            retrieval_mode=request_mode,
            threshold_version=threshold_version,
            index_versions=index_versions,
            resolution_status=resolution,
            candidate_count=len(candidates),
            rerank_count=len(reranked),
            primary_count=len(primary),
            dependency_count=len(dependencies),
            supplemental_count=0,
            latency_ms=latency_ms,
            selected_object_ids=[value.object_id for value in primary if value.object_id],
            metrics_json={},
        )

        reranked_ids = {value.source_id for value in reranked}

        await self._evaluations.add_traces(
            run.id,
            [
                {
                    "source_id": candidate.source_id,
                    "object_id": candidate.object_id,
                    "source_type": candidate.source_type.value,
                    "rank": rank,
                    "channel_rank": candidate.channel_rank,
                    "raw_score": candidate.feature_scores.get("raw", candidate.score),
                    "feature_scores": candidate.feature_scores,
                    "fused_score": candidate.score,
                    "evidence_tier": candidate.evidence_tier.value,
                    "decision": "selected"
                    if candidate.object_id in selected_ids
                    else "reranked"
                    if candidate.source_id in reranked_ids
                    else "rejected",
                    "reason_codes": candidate.reasons,
                    "representation": None,
                    "hydrated_chars": 0,
                    "tutor_used": False,
                }
                for rank, candidate in enumerate(candidates, 1)
            ],
        )

        return run.id

    async def _record_events(
        self,
        *,
        session_id: str,
        book_id: str,
        run_id: str | None,
        candidates: list[SourceCandidate],
        primary: list[ContextObject],
        dependencies: list[ContextObject],
    ) -> None:

        if self._events is None:
            return

        rows: list[dict[str, object]] = []

        seen: set[str] = set()

        for candidate in candidates:
            if candidate.object_id and candidate.object_id not in seen:
                seen.add(candidate.object_id)

                rows.append(
                    _event_row(
                        session_id,
                        book_id,
                        candidate.object_id,
                        run_id,
                        RetrievalEventType.RETRIEVED,
                        {"source_type": candidate.source_type.value},
                    )
                )

        for obj in primary:
            rows.append(
                _event_row(
                    session_id,
                    book_id,
                    obj.object_id,
                    run_id,
                    RetrievalEventType.SELECTED,
                    {"role": "primary"},
                )
            )

        for obj in [*primary, *dependencies]:
            rows.append(
                _event_row(
                    session_id,
                    book_id,
                    obj.object_id,
                    run_id,
                    RetrievalEventType.INJECTED,
                    {"role": obj.role.value, "representation": obj.representation.value},
                )
            )

        await self._events.append_many(rows)

    async def _index_versions(self, book_id: str) -> dict[str, str]:

        if self._manifests is None:
            return {}

        manifests = await self._manifests.list_for_book(book_id)

        return {value.asset_type: value.version for value in manifests if value.status == "ready"}

    @staticmethod
    def _block_candidate(block: DocumentBlock, source_type: SourceType, score: float) -> SourceCandidate:

        return SourceCandidate(
            source_id=f"block:{block.id}",
            block_id=block.id,
            source_type=source_type,
            object_type=block.block_type.value,
            label=block.label,
            page_start=block.page_start,
            order_index=block.order_index,
            heading_path=block.heading_path,
            score=score,
            confidence="high" if source_type in {SourceType.EXACT_LABEL, SourceType.TERM_DICTIONARY} else "medium",
            preview=block.text[:400],
            reasons=[source_type.value],
        )

    async def _outline(self, book_id: str) -> list[dict[str, str]]:

        if self._sections is None:
            return []

        rows = await self._sections.list_by_book(book_id)

        return [{"section_id": row.id, "title": row.title} for row in rows[:200]]


def _object_candidate(row: TextbookObject, confidence: float) -> SourceCandidate:

    block_id = next(iter(row.statement_block_ids or row.body_block_ids or row.source_block_ids), None)

    return SourceCandidate(
        source_id=f"relation:{row.id}",
        object_id=row.id,
        block_id=block_id,
        source_type=SourceType.RELATION,
        object_type=row.object_type,
        label=row.canonical_label,
        page_start=row.page_start,
        heading_path=list(row.heading_path),
        score=confidence * 50,
        confidence="high" if confidence >= 0.9 else "medium",
        preview=row.display_name or row.canonical_label or row.object_type,
        reasons=["approved_relation"],
    )


def _low_margin(selected: list[SourceCandidate]) -> bool:

    return (
        len(selected) > 1
        and selected[0].priority_tier == selected[1].priority_tier
        and selected[0].score - selected[1].score < 3.0
    )


def _needs_llm_rerank(candidates: list[SourceCandidate]) -> bool:

    if len(candidates) < 2 or candidates[0].priority_tier.value == "protected":
        return False

    return candidates[0].score >= 55.0 and candidates[0].score - candidates[1].score <= 1.5


def _needs_dedicated_rerank(candidates: list[SourceCandidate], request: TextbookSearchRequest) -> bool:

    if len(candidates) < 2 or request.user_language == request.book_language:
        return False

    if request.user_language not in {"zh", "en", "mixed"} or request.book_language not in {"zh", "en"}:
        return False

    top, runner_up = candidates[:2]

    return top.score >= 60.0 and top.score - runner_up.score < 0.50


_CROSS_LANGUAGE_SECTION_TERMS = (
    ("紧扩张", "compact extension"),
    ("紧致扩张", "compact extension"),
    ("相对弱混合", "relatively weak-mixing"),
    ("弱混合扩张", "weak-mixing extension"),
    ("等分布", "equidistribution"),
    ("均匀分布", "equidistribution"),
    ("唯一遍历", "unique ergodicity"),
    ("遍历分解", "ergodic decomposition"),
)


def _cross_language_heading_fit(query: str, candidate: SourceCandidate) -> float:

    query_text = query.casefold()

    heading_text = " ".join([candidate.label or "", *candidate.heading_path]).casefold()

    matched = sum(
        (zh in query_text and en in heading_text) or (en in query_text and zh in heading_text)
        for zh, en in _CROSS_LANGUAGE_SECTION_TERMS
    )

    return min(1.0, float(matched))


def _event_row(
    session_id: str,
    book_id: str,
    object_id: str | None,
    run_id: str | None,
    event_type: RetrievalEventType,
    payload: dict[str, object],
) -> dict[str, object]:

    return {
        "session_id": session_id,
        "book_id": book_id,
        "object_id": object_id,
        "retrieval_run_id": run_id,
        "event_type": event_type.value,
        "payload": payload,
    }
