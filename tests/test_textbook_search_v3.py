from structured_math_retrieval.textbook_search.eval_runner import mcnemar_exact
from structured_math_retrieval.textbook_search.hydrator import _proof_skeleton
from structured_math_retrieval.textbook_search.models import (
    ListwiseRerankOutput,
    PriorityTier,
    RetrievalMode,
    SemanticQueryRole,
    SourceCandidate,
    SourceType,
)
from structured_math_retrieval.textbook_search.query_planner import build_search_request
from structured_math_retrieval.textbook_search.ranker import (
    aggregate_object_candidates,
    rerank_candidates_v3,
    select_primary_v3,
)
from structured_math_retrieval.textbook_search.service import _cross_language_heading_fit, _needs_dedicated_rerank


def _request(message: str):
    return build_search_request(
        session_id="session",
        book_id="book",
        chapter_id=None,
        user_message=message,
        focus_ref=None,
        target_reference=None,
        source_requirement="textbook_required",
    )


def test_planner_v3_contract_has_bounded_semantic_intents_and_dynamic_ranges() -> None:
    request = _request("请找和 Example 1.1 类似的其他例子")
    plan = request.retrieval_plan_v3

    assert plan is not None
    assert plan.mode is RetrievalMode.SIMILAR_EXAMPLES
    assert plan.primary_range == (1, 3)
    assert 1 <= len(plan.semantic_queries) <= 3
    assert plan.semantic_queries[0].role is SemanticQueryRole.DIRECT_MATCH
    assert "duplicate_example" in plan.negative_constraints
    assert plan.scope.max_relation_hops == 0


def test_object_aggregation_merges_queries_and_channels_without_losing_audit_features() -> None:
    candidates = [
        SourceCandidate(
            source_id="chunk:a:q0",
            object_id="object-a",
            source_type=SourceType.SEMANTIC,
            score=42.0,
            query_role_scores={"direct_match": 42.0},
        ),
        SourceCandidate(
            source_id="chunk:b:q1",
            object_id="object-a",
            source_type=SourceType.SEMANTIC,
            score=38.0,
            query_role_scores={"contrast": 38.0},
        ),
        SourceCandidate(
            source_id="block:a",
            object_id="object-a",
            source_type=SourceType.FTS,
            score=20.0,
        ),
    ]

    aggregated = aggregate_object_candidates(candidates)

    assert len(aggregated) == 1
    assert set(aggregated[0].query_role_scores) == {"direct_match", "contrast"}
    assert set(aggregated[0].matched_source_types) == {SourceType.SEMANTIC, SourceType.FTS}
    assert aggregated[0].feature_scores["aggregated_hits"] == 3.0


def test_query_object_reranker_applies_object_type_and_negative_constraints() -> None:
    request = _request("课本里有哪些相关定理？")
    candidates = [
        SourceCandidate(
            source_id="theorem",
            object_id="t1",
            source_type=SourceType.SEMANTIC,
            object_type="theorem",
            score=44.0,
            preview="A convergence theorem with conditions and conclusion.",
            query_role_scores={"direct_match": 44.0},
        ),
        SourceCandidate(
            source_id="exercise",
            object_id="e1",
            source_type=SourceType.SEMANTIC,
            object_type="exercise",
            score=49.0,
            preview="Exercise about convergence.",
            query_role_scores={"direct_match": 49.0},
        ),
    ]

    ranked = rerank_candidates_v3(candidates, request, limit=8)

    assert ranked[0].object_id == "t1"
    assert ranked[0].reranker == "multilingual_query_object_v3"
    assert [value.object_id for value in ranked] == ["t1"]


def test_cross_language_statement_family_and_singular_object_contract() -> None:
    request = _request("想找紧扩张下 SZ 性质从下层传到上层的结论，应检索哪条？")
    plan = request.retrieval_plan_v3

    assert request.retrieval_mode is RetrievalMode.RELATED_THEOREMS
    assert request.object_types == ["theorem", "lemma", "proposition", "corollary"]
    assert plan is not None
    assert plan.target_object_types == request.object_types
    assert plan.primary_range == (1, 1)


def test_explicit_singular_wins_over_descriptive_plural_words() -> None:
    request = _request("哪个例子说明有限多个位置，并比较两种度量？")

    assert request.retrieval_plan_v3 is not None
    assert request.retrieval_plan_v3.primary_range == (1, 1)


def test_selector_stops_when_second_object_is_redundant() -> None:
    request = _request("请找和 Example 1.1 类似的其他例子")
    candidates = [
        SourceCandidate(
            source_id="a",
            object_id="a",
            source_type=SourceType.SEMANTIC,
            object_type="example",
            score=90.0,
            preview="Let x be positive and apply monotone convergence to the sequence.",
            priority_tier=PriorityTier.ORDINARY,
            constraint_coverage=1.0,
            reranker="query_object_v3",
        ),
        SourceCandidate(
            source_id="b",
            object_id="b",
            source_type=SourceType.SEMANTIC,
            object_type="example",
            score=85.0,
            preview="Let x be positive and apply monotone convergence to the sequence.",
            priority_tier=PriorityTier.ORDINARY,
            constraint_coverage=1.0,
            reranker="query_object_v3",
        ),
    ]

    decision = select_primary_v3(candidates, request, limit=3)

    assert [value.object_id for value in decision.selected] == ["a"]
    assert decision.stop_reason == "marginal_gain_below_0.08"
    assert decision.rejected[0].rejection_reason == "redundant"


def test_low_confidence_candidate_is_not_injected() -> None:
    request = _request("教材里说了什么？")
    candidates = [
        SourceCandidate(
            source_id="a",
            object_id="a",
            source_type=SourceType.SEMANTIC,
            score=50.0,
            preview="Possibly related passage.",
            constraint_coverage=1.0,
            reranker="query_object_v3",
        ),
        SourceCandidate(
            source_id="b",
            object_id="b",
            source_type=SourceType.SEMANTIC,
            score=48.0,
            preview="Another possibly related passage.",
            constraint_coverage=1.0,
            reranker="query_object_v3",
        ),
    ]

    decision = select_primary_v3(candidates, request, limit=3)

    assert decision.status.value == "ambiguous"
    assert decision.selected == []
    assert any(value.rejection_reason == "low_confidence" for value in decision.rejected)


def test_proof_compact_is_a_key_step_skeleton_instead_of_head_tail_truncation() -> None:
    proof = "\n".join(
        [
            "We prove the desired convergence.",
            "Suppose the sequence is bounded.",
            "Choose a convergent subsequence.",
            "Because the limit is unique, every subsequence has the same limit.",
            "Therefore the original sequence converges.",
            "This proves the claim.",
        ]
    )

    compact = _proof_skeleton(proof)

    assert "Choose a convergent subsequence" in compact
    assert "Therefore the original sequence converges" in compact
    assert "[…]" not in compact


def test_mcnemar_exact_reports_discordant_pairs() -> None:
    result = mcnemar_exact(
        {"a": False, "b": True, "c": False, "d": True},
        {"a": True, "b": True, "c": True, "d": False},
    )

    assert result["current_only"] == 2.0
    assert result["baseline_only"] == 1.0
    assert 0.0 <= result["p_value"] <= 1.0


def test_listwise_schema_normalizes_bounded_alternative_shapes_and_levels() -> None:
    output = ListwiseRerankOutput.model_validate(
        {
            "ranked_candidates": [
                {
                    "object_id": "object-a",
                    "role": "primary",
                    "score": 92,
                }
            ]
        }
    )
    categorical = ListwiseRerankOutput.model_validate(
        {
            "items": [
                {
                    "object_id": "object-b",
                    "direct_relevance": "high",
                    "constraint_coverage": "full",
                    "role_fit": "support",
                    "conflict_risk": "none",
                    "reason_code": "direct_match",
                }
            ]
        }
    )

    assert output.items[0].direct_relevance == 0.92
    assert categorical.items[0].constraint_coverage == 1.0
    assert categorical.items[0].conflict_risk == 0.0


def test_dedicated_reranker_only_triggers_on_close_cross_language_pair() -> None:
    request = _request("哪条结论说明这个性质？").model_copy(update={"book_language": "en"})
    close = [
        SourceCandidate(source_id="a", object_id="a", source_type=SourceType.SEMANTIC, score=70.0),
        SourceCandidate(source_id="b", object_id="b", source_type=SourceType.SEMANTIC, score=69.7),
    ]
    separated = [close[0], close[1].model_copy(update={"score": 67.0})]

    assert _needs_dedicated_rerank(close, request) is True
    assert _needs_dedicated_rerank(separated, request) is False


def test_cross_language_heading_fit_uses_general_math_term_mapping() -> None:
    candidate = SourceCandidate(
        source_id="compact-extension",
        object_id="compact-extension",
        source_type=SourceType.SEMANTIC,
        heading_path=["Chapter 7", "SZ for Compact Extensions"],
    )

    assert _cross_language_heading_fit("紧扩张下 SZ 性质传递", candidate) == 1.0
    assert _cross_language_heading_fit("弱混合扩张", candidate) == 0.0
