from unittest.mock import AsyncMock, MagicMock

import pytest

from structured_math_retrieval.providers.reranking import RerankResult, RerankScore
from structured_math_retrieval.textbook_search.models import SourceCandidate, SourceType
from structured_math_retrieval.textbook_search.query_planner import build_search_request
from structured_math_retrieval.textbook_search.service import TextbookSearchService, _needs_dedicated_rerank


def _request(user_language: str, book_language: str):
    return build_search_request(
        session_id="test", book_id="book", chapter_id=None,
        user_message="查找相关结论", focus_ref=None, target_reference=None,
        source_requirement="textbook_required",
    ).model_copy(update={"user_language": user_language, "book_language": book_language})


def _candidates(scores):
    return [
        SourceCandidate(source_id=f"candidate-{i}", object_id=f"object-{i}",
                        source_type=SourceType.SEMANTIC, score=score)
        for i, score in enumerate(scores)
    ]


def _service(reranker):
    service = TextbookSearchService(
        books=MagicMock(), blocks=MagicMock(), working_set=MagicMock(), dedicated_reranker=reranker,
    )
    service._hydrator.hydrate = AsyncMock(return_value=[])
    return service


@pytest.mark.parametrize("user_language", ["zh", "en", "mixed", "unknown"])
@pytest.mark.parametrize("book_language", ["zh", "en", "mixed", "unknown"])
def test_dedicated_gate_does_not_restrict_language(user_language, book_language):
    assert _needs_dedicated_rerank(_candidates([70.0, 69.7]), _request(user_language, book_language))


@pytest.mark.parametrize(
    ("scores", "expected"),
    [([], False), ([80.0], False), ([59.99, 59.8], False),
     ([60.0, 59.51], True), ([60.0, 59.5], False),
     ([70.0, 69.7], True), ([70.0, 69.499], False), ([70.0, 70.0], True)],
)
def test_dedicated_gate_retains_numeric_boundaries(scores, expected):
    assert _needs_dedicated_rerank(_candidates(scores), _request("zh", "mixed")) is expected


@pytest.mark.parametrize(("user_language", "book_language"), [("zh", "zh"), ("zh", "mixed"), ("en", "en")])
async def test_same_and_mixed_language_pairs_use_pure_model_scores(user_language, book_language):
    reranker = AsyncMock()
    reranker.rerank.return_value = RerankResult(
        scores=(RerankScore(index=0, relevance_score=0.4), RerankScore(index=1, relevance_score=0.6)),
        model="offline-test", latency_ms=0.0,
    )
    service = _service(reranker)
    ranked, trace = await service._maybe_dedicated_rerank(
        _candidates([70.0, 69.7]), _request(user_language, book_language),
    )
    assert trace["triggered"] is True and trace["used"] is True
    assert [candidate.score for candidate in ranked] == [60.0, 40.0]
    reranker.rerank.assert_awaited_once()


async def test_dedicated_reranker_still_requires_provider():
    service = _service(None)
    candidates = _candidates([70.0, 69.7])
    ranked, trace = await service._maybe_dedicated_rerank(candidates, _request("zh", "mixed"))
    assert ranked is candidates
    assert trace["triggered"] is False and trace["used"] is False
    service._hydrator.hydrate.assert_not_awaited()


async def test_dedicated_reranker_preserves_exception_fallback():
    reranker = AsyncMock()
    reranker.rerank.side_effect = TimeoutError
    service = _service(reranker)
    candidates = _candidates([70.0, 69.7])
    ranked, trace = await service._maybe_dedicated_rerank(candidates, _request("en", "en"))
    assert ranked is candidates
    assert trace["triggered"] is True and trace["used"] is False
    assert trace["fallback_reason"] == "TimeoutError"
