"""Draft-set generation and deterministic retrieval metrics."""

from __future__ import annotations

import math
from hashlib import sha256
from typing import Any

from structured_math_retrieval.db.repositories.textbook_v2 import (
    RetrievalEvaluationRepository,
    TextbookObjectRepository,
)
from structured_math_retrieval.db.schema import RetrievalEvaluationCase, TextbookObject
from structured_math_retrieval.textbook_search.models import SearchContext

METRICS_VERSION = "smr-object-metrics-2"


class RetrievalEvaluationService:
    # Keep version metadata separate from numeric metric aggregates.
    metrics_version = METRICS_VERSION

    def __init__(self, *, evaluations: RetrievalEvaluationRepository, objects: TextbookObjectRepository) -> None:
        self._evaluations = evaluations
        self._objects = objects

    async def create_draft_dataset(
        self,
        *,
        name: str,
        split: str,
        book_id: str,
        count: int,
        book_language: str,
    ) -> list[RetrievalEvaluationCase]:
        dataset = await self._evaluations.get_or_create_dataset(
            name=name,
            split=split,
            book_ids=[book_id],
        )
        objects = await self._objects.list_for_book(book_id)
        cases = _draft_cases(objects, count=count, language=book_language)
        return await self._evaluations.replace_draft_cases(dataset.id, cases)

    @staticmethod
    def metrics(case: RetrievalEvaluationCase, context: SearchContext) -> dict[str, float]:
        """Use E | A as binary relevance; credit a ranked object only once (v2)."""
        selected = [obj.object_id for obj in context.primary_objects if obj.object_id]
        candidate_payload = context.trace_summary.get("candidate_object_ids", [])
        candidate_trace = candidate_payload if isinstance(candidate_payload, list) else []
        candidate_ids = [value for value in candidate_trace if isinstance(value, str)] or [
            candidate.object_id for candidate in context.available_candidates if candidate.object_id
        ]
        reranked_payload = context.trace_summary.get("reranked_object_ids", [])
        reranked_trace = reranked_payload if isinstance(reranked_payload, list) else []
        ranked_ids = [value for value in reranked_trace if isinstance(value, str)] or [
            candidate.object_id for candidate in context.available_candidates if candidate.object_id
        ]
        expected = set(case.expected_primary_object_ids)
        acceptable = expected | set(case.acceptable_object_ids)
        forbidden = set(case.forbidden_object_ids)
        true_positive = len(set(selected) & acceptable)
        precision = true_positive / len(selected) if selected else float(not acceptable)
        recall = true_positive / len(acceptable) if acceptable else float(not selected)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        gains = [
            1.0 if value in acceptable and value not in ranked_ids[:index] else 0.0
            for index, value in enumerate(ranked_ids[:5])
        ]
        dcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))
        ideal = sum(1.0 / math.log2(index + 2) for index in range(min(5, len(acceptable))))
        return {
            "candidate_recall": float(bool(set(candidate_ids) & expected)) if expected else float(not candidate_ids),
            "top1_gold_accuracy": float(bool(ranked_ids and ranked_ids[0] in acceptable)),
            "top2_gold_accuracy": float(bool(set(ranked_ids[:2]) & acceptable)),
            "primary_precision": precision,
            "primary_recall": recall,
            "primary_f1": f1,
            "ndcg_at_5": dcg / ideal if ideal else 0.0,
            "forbidden_rate": float(bool(set(selected) & forbidden)),
            "status_correct": float(context.resolution_status.value == case.expected_status),
            "within_budget": float(len(selected) <= case.max_primary),
            "duplicate_primary_rate": float(len(selected) != len(set(selected))),
            "context_precision": precision,
        }


def _draft_cases(objects: list[TextbookObject], *, count: int, language: str) -> list[dict[str, Any]]:
    eligible = [obj for obj in objects if obj.canonical_label or obj.display_name]
    eligible.sort(key=lambda obj: (obj.page_start or 0, obj.id))
    if not eligible:
        raise ValueError("cannot draft evaluation cases without active textbook objects")
    negative_count = min(4, max(1, count // 8))
    positive_count = count - negative_count
    selected = [eligible[index * len(eligible) // positive_count] for index in range(positive_count)]
    cases: list[dict[str, Any]] = []
    for index, obj in enumerate(selected):
        name = obj.canonical_label or obj.display_name or obj.object_type
        cross_language = language == "en" and index % 4 == 1
        if language == "zh":
            query = f"请定位教材中的{name}，并说明它的准确内容。"
        elif cross_language:
            query = f"请用中文解释教材中的 {name}，并保留英文术语。"
        else:
            query = f"Locate {name} in the textbook and state its exact mathematical content."
        cases.append(
            {
                "book_id": obj.book_id,
                "chapter_id": None,
                "user_message": query,
                "focus_ref": obj.canonical_label,
                "source_requirement": "textbook_required",
                "expected_section_ids": [obj.section_id] if obj.section_id else [],
                "expected_primary_object_ids": [obj.id],
                "acceptable_object_ids": [],
                "forbidden_object_ids": [],
                "max_primary": 1,
                "expected_mode": "exact_reference" if obj.canonical_label else "broad_discovery",
                "expected_status": "resolved",
                "relation_type": None,
                "relation_direction": None,
                "expected_dependency_ids": [],
                "evidence_block_ids": obj.source_block_ids,
                "review_status": "pending",
                "revision": 1,
                "tags": ["draft", obj.object_type, "cross_language" if cross_language else "same_language"],
            }
        )
    forbidden = [obj.id for obj in eligible[: min(3, len(eligible))]]
    for index in range(negative_count):
        token = sha256(f"{eligible[0].book_id}:{index}".encode()).hexdigest()[:8]
        query = (
            f"请定位本书中的 Theorem 999.{index + 1}-{token}。"
            if language == "zh"
            else f"Locate Theorem 999.{index + 1}-{token} in this textbook."
        )
        cases.append(
            {
                "book_id": eligible[0].book_id,
                "chapter_id": None,
                "user_message": query,
                "focus_ref": f"Theorem 999.{index + 1}-{token}",
                "source_requirement": "exact_passage_required",
                "expected_section_ids": [],
                "expected_primary_object_ids": [],
                "acceptable_object_ids": [],
                "forbidden_object_ids": forbidden,
                "max_primary": 0,
                "expected_mode": "exact_reference",
                "expected_status": "unresolved",
                "relation_type": None,
                "relation_direction": None,
                "expected_dependency_ids": [],
                "evidence_block_ids": [],
                "review_status": "pending",
                "revision": 1,
                "tags": ["draft", "hard_negative", "unresolved"],
            }
        )
    return cases
