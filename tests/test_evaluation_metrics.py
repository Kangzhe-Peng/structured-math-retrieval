from __future__ import annotations

import itertools
import math

import pytest

from structured_math_retrieval.db.schema import RetrievalEvaluationCase
from structured_math_retrieval.textbook_search.evaluation import METRICS_VERSION, RetrievalEvaluationService
from structured_math_retrieval.textbook_search.models import ContextObject, ResolutionStatus, SearchContext


def _case(expected: list[str], acceptable: list[str]) -> RetrievalEvaluationCase:
    return RetrievalEvaluationCase(
        expected_primary_object_ids=expected,
        acceptable_object_ids=acceptable,
        forbidden_object_ids=[],
        expected_status="resolved",
        max_primary=5,
    )


def _context(selected: list[str], ranked: list[str]) -> SearchContext:
    # Other retrieval fields are irrelevant to this metric-only unit test.
    return SearchContext.model_construct(
        primary_objects=[ContextObject.model_construct(object_id=value) for value in selected],
        trace_summary={"candidate_object_ids": ranked, "reranked_object_ids": ranked},
        resolution_status=ResolutionStatus.RESOLVED,
    )


def test_metrics_version_marks_union_relevance_definition() -> None:
    assert METRICS_VERSION == RetrievalEvaluationService.metrics_version == "smr-object-metrics-2"


def test_expected_and_acceptable_hits_do_not_overflow() -> None:
    scores = RetrievalEvaluationService.metrics(_case(["a"], ["b"]), _context(["a", "b"], ["a", "b"]))
    for metric in ("primary_precision", "primary_recall", "primary_f1", "context_precision", "ndcg_at_5"):
        assert scores[metric] == 1.0


@pytest.mark.parametrize(
    ("expected", "acceptable", "selected", "ranked", "precision", "recall", "ndcg"),
    [
        (["a"], ["b"], ["b"], ["b"], 1.0, 0.5, 1.0 / (1.0 + 1.0 / math.log2(3))),
        ([], ["b"], ["b"], ["b"], 1.0, 1.0, 1.0),
        (["a"], ["a", "b"], ["a", "b"], ["a", "b"], 1.0, 1.0, 1.0),
        (["a"], [], ["a", "a"], ["a", "a"], 0.5, 1.0, 1.0),
        (["a"], ["b"], ["a", "b"], ["a", "a", "b"], 1.0, 1.0, 1.5 / (1.0 + 1.0 / math.log2(3))),
        (["a"], [], [], [], 0.0, 0.0, 0.0),
        ([], [], [], [], 1.0, 1.0, 0.0),
        ([], [], ["x"], ["x"], 0.0, 0.0, 0.0),
        (["a"], ["b"], [], [], 0.0, 0.0, 0.0),
        (["a"], [], ["a"], ["x", "y", "z", "u", "v", "a"], 1.0, 1.0, 0.0),
    ],
)
def test_metric_relevance_edge_cases(expected, acceptable, selected, ranked, precision, recall, ndcg) -> None:
    scores = RetrievalEvaluationService.metrics(_case(expected, acceptable), _context(selected, ranked))
    assert scores["primary_precision"] == pytest.approx(precision)
    assert scores["primary_recall"] == pytest.approx(recall)
    assert scores["ndcg_at_5"] == pytest.approx(ndcg)


def test_metric_bounds_for_empty_overlapping_and_duplicate_inputs() -> None:
    subsets = [[], ["a"], ["b"], ["a", "b"]]
    predictions = [list(values) for size in range(3) for values in itertools.product(("a", "b", "x"), repeat=size)]
    for expected, acceptable in itertools.product(subsets, repeat=2):
        case = _case(expected, acceptable)
        for selected, ranked in itertools.product(predictions, repeat=2):
            scores = RetrievalEvaluationService.metrics(case, _context(selected, ranked))
            for metric in ("primary_precision", "primary_recall", "primary_f1", "context_precision", "ndcg_at_5"):
                assert 0.0 <= scores[metric] <= 1.0, (metric, expected, acceptable, selected, ranked, scores)


def test_single_expected_without_alternatives_preserves_legacy_scores() -> None:
    predictions = [list(values) for size in range(4) for values in itertools.permutations(("a", "b", "x"), size)]
    for selected, ranked in itertools.product(predictions, repeat=2):
        hits = len(set(selected) & {"a"})
        precision = hits / len(selected) if selected else 0.0
        recall = float(hits)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        dcg = sum(float(value == "a") / math.log2(index + 2) for index, value in enumerate(ranked[:5]))
        scores = RetrievalEvaluationService.metrics(_case(["a"], []), _context(selected, ranked))
        assert scores["primary_precision"] == scores["context_precision"] == precision
        assert scores["primary_recall"] == recall
        assert scores["primary_f1"] == f1
        assert scores["ndcg_at_5"] == dcg
