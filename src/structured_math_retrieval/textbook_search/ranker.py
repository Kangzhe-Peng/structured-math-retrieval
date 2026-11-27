"""Auditable priority fusion, deterministic reranking and calibrated rejection."""

from __future__ import annotations

from structured_math_retrieval.textbook_search.models import (
    EvidenceTier,
    PriorityTier,
    ResolutionStatus,
    RetrievalMode,
    RetrievalPlanV3,
    SelectionDecision,
    SourceCandidate,
    SourceType,
    TextbookSearchRequest,
)

_SOURCE_BOOST = {
    SourceType.EXACT_LABEL: 100.0,
    SourceType.FOCUS: 90.0,
    SourceType.WORKING_SET: 80.0,
    SourceType.USER_QUOTE: 75.0,
    SourceType.TERM_DICTIONARY: 45.0,
    SourceType.RELATION: 30.0,
    SourceType.SEMANTIC: 20.0,
    SourceType.FTS: 10.0,
    SourceType.STRUCTURE: 8.0,
}
_PROTECTED = {SourceType.EXACT_LABEL, SourceType.USER_QUOTE, SourceType.TERM_DICTIONARY}
_V3_PROTECTED = {SourceType.EXACT_LABEL}
_UNDERSTANDING_CUES = ("怎么理解", "如何理解", "是什么", "定义", "what is", "understand", "explain")
_DEFINITION_CUES = (
    "definition is the following",
    "we define",
    "is defined as",
    "is called",
    "称为",
    "定义为",
)
_MIN_SCORE = {
    RetrievalMode.EXACT_REFERENCE: 70.0,
    RetrievalMode.SIMILAR_EXAMPLES: 18.0,
    RetrievalMode.RELATED_THEOREMS: 18.0,
    RetrievalMode.SIMILAR_PROOFS: 18.0,
    RetrievalMode.DEPENDENCY_LOOKUP: 20.0,
    RetrievalMode.BROAD_DISCOVERY: 22.0,
    RetrievalMode.NONE: float("inf"),
}


def rerank_candidates(
    candidates: list[SourceCandidate], request: TextbookSearchRequest, *, limit: int
) -> list[SourceCandidate]:
    deduped: dict[str, SourceCandidate] = {}
    for candidate in candidates:
        key = candidate.object_id or candidate.block_id or candidate.source_id
        source_score = _SOURCE_BOOST[candidate.source_type]
        type_score = 25.0 if request.object_types and candidate.object_type in request.object_types else 0.0
        intent_score = _query_intent_boost(request.user_message, candidate)
        evidence_score = 8.0 if candidate.confidence == "high" else 3.0 if candidate.confidence == "medium" else 0.0
        priority = PriorityTier.PROTECTED if candidate.source_type in _PROTECTED else PriorityTier.ORDINARY
        evidence = _evidence_tier(candidate)
        features = {
            "raw": candidate.score,
            "source": source_score,
            "object_type": type_score,
            "query_intent": intent_score,
            "evidence": evidence_score,
        }
        score = sum(features.values())
        ranked = candidate.model_copy(
            update={
                "score": score,
                "priority_tier": priority,
                "evidence_tier": evidence,
                "feature_scores": features,
            }
        )
        previous = deduped.get(key)
        if previous is None or (priority is PriorityTier.PROTECTED, score) > (
            previous.priority_tier is PriorityTier.PROTECTED,
            previous.score,
        ):
            deduped[key] = ranked
    return sorted(
        deduped.values(),
        key=lambda item: (
            item.priority_tier is not PriorityTier.PROTECTED,
            -item.score,
            item.page_start or 0,
            item.source_id,
        ),
    )[:limit]


def select_primary(
    candidates: list[SourceCandidate],
    *,
    allowed_types: list[str],
    limit: int,
    mode: RetrievalMode | None = None,
) -> list[SourceCandidate]:
    retrieval_mode = mode or RetrievalMode.BROAD_DISCOVERY
    threshold = _MIN_SCORE[retrieval_mode]
    eligible = [
        item
        for item in candidates
        if item.confidence in {"high", "medium"}
        and (not allowed_types or item.object_type in allowed_types)
        and (item.source_type is not SourceType.STRUCTURE or "anchored_structure" in item.reasons)
        and (item.priority_tier is PriorityTier.PROTECTED or item.score >= threshold)
    ]
    protected = [item for item in eligible if item.priority_tier is PriorityTier.PROTECTED]
    ordinary = [item for item in eligible if item.priority_tier is PriorityTier.ORDINARY]
    selected: list[SourceCandidate] = []
    for candidate in [*protected, *ordinary]:
        selected.append(candidate)
        if len(selected) >= limit:
            break
    return selected


def threshold_for(mode: RetrievalMode) -> float:
    return _MIN_SCORE[mode]


def aggregate_object_candidates(candidates: list[SourceCandidate]) -> list[SourceCandidate]:
    """Collapse chunk/query/channel hits into one auditable mathematical object."""

    grouped: dict[str, list[SourceCandidate]] = {}
    for candidate in candidates:
        key = candidate.object_id or candidate.block_id or candidate.source_id
        grouped.setdefault(key, []).append(candidate)
    aggregated: list[SourceCandidate] = []
    for values in grouped.values():
        strongest = max(
            values,
            key=lambda value: (
                value.source_type in _PROTECTED,
                value.score,
                value.boundary_confidence,
            ),
        )
        channel_scores: dict[str, float] = {}
        query_role_scores: dict[str, float] = {}
        reasons: list[str] = []
        sources: list[SourceType] = []
        for value in values:
            channel_scores[value.source_type.value] = max(
                channel_scores.get(value.source_type.value, float("-inf")), value.score
            )
            for role, score in value.query_role_scores.items():
                query_role_scores[role] = max(query_role_scores.get(role, float("-inf")), score)
            sources.append(value.source_type)
            reasons.extend(value.reasons)
        semantic_values = [value for key, value in channel_scores.items() if key == SourceType.SEMANTIC.value]
        best_semantic = max(semantic_values, default=0.0)
        mean_semantic = sum(value.score for value in values if value.source_type is SourceType.SEMANTIC) / max(
            1, sum(value.source_type is SourceType.SEMANTIC for value in values)
        )
        aggregated.append(
            strongest.model_copy(
                update={
                    "score": max(value.score for value in values),
                    "channel_scores": channel_scores,
                    "query_role_scores": query_role_scores,
                    "matched_source_types": list(dict.fromkeys(sources)),
                    "reasons": list(dict.fromkeys([*reasons, "object_aggregated"])),
                    "feature_scores": {
                        **strongest.feature_scores,
                        "best_semantic": best_semantic,
                        "mean_semantic": mean_semantic,
                        "query_role_count": float(len(query_role_scores)),
                        "channel_count": float(len(set(sources))),
                        "aggregated_hits": float(len(values)),
                    },
                }
            )
        )
    return aggregated


def rerank_candidates_v3(
    candidates: list[SourceCandidate],
    request: TextbookSearchRequest,
    *,
    limit: int,
) -> list[SourceCandidate]:
    """Joint query-object scoring over compact candidate views.

    The online-safe implementation is deterministic and uses the semantic scores
    already produced by the embedding model. Its feature contract is also the
    input/output boundary for later cross-encoder or LLM listwise bake-offs.
    """

    plan = request.retrieval_plan_v3
    if plan is None:
        return rerank_candidates(candidates, request, limit=limit)
    ranked: list[SourceCandidate] = []
    query_terms = _term_units(" ".join([request.user_message, *plan.target_concepts]))
    aggregated = aggregate_object_candidates([value for value in candidates if value.object_id])
    if plan.target_object_types:
        typed = [value for value in aggregated if value.object_type in plan.target_object_types]
        # An explicit object-family request is a prefilter, not a small score bonus.
        # Keep the all-type fallback only for registries whose object boundaries are
        # incomplete, so a malformed index does not turn a recall into an empty set.
        aggregated = typed or aggregated
    for candidate in aggregated:
        candidate_terms = _term_units(
            " ".join([candidate.label or "", " ".join(candidate.heading_path), candidate.preview])
        )
        lexical_overlap = _jaccard(query_terms, candidate_terms)
        type_fit = 1.0 if not plan.target_object_types or candidate.object_type in plan.target_object_types else 0.0
        constraint_coverage = _constraint_coverage(plan, candidate, candidate_terms)
        conflict_risk = _conflict_risk(plan, candidate, candidate_terms)
        semantic_raw = max(
            candidate.channel_scores.get(SourceType.SEMANTIC.value, 0.0),
            candidate.feature_scores.get("best_semantic", 0.0),
        )
        semantic = max(0.0, min(1.0, semantic_raw / 50.0))
        role_coverage = min(1.0, len(candidate.query_role_scores) / max(1, len(plan.semantic_queries)))
        channel_support = min(1.0, len(candidate.matched_source_types) / 3.0)
        exact = candidate.source_type in _V3_PROTECTED or SourceType.EXACT_LABEL in candidate.matched_source_types
        features = {
            **candidate.feature_scores,
            "semantic_relevance": semantic,
            "lexical_overlap": lexical_overlap,
            "object_type_fit": type_fit,
            "constraint_coverage": constraint_coverage,
            "query_role_coverage": role_coverage,
            "channel_support": channel_support,
            "boundary_confidence": candidate.boundary_confidence,
            "conflict_risk": conflict_risk,
        }
        score = (
            42.0 * semantic
            + 12.0 * lexical_overlap
            + 14.0 * type_fit
            + 14.0 * constraint_coverage
            + 7.0 * role_coverage
            + 5.0 * channel_support
            + 6.0 * candidate.boundary_confidence
            - 35.0 * conflict_risk
        )
        if exact:
            score = max(score, 100.0)
        priority = PriorityTier.PROTECTED if exact else PriorityTier.ORDINARY
        role_fit = "reject" if conflict_risk >= 0.8 else _role_fit(plan, candidate)
        ranked.append(
            candidate.model_copy(
                update={
                    "score": score,
                    "priority_tier": priority,
                    "evidence_tier": _evidence_tier(candidate),
                    "feature_scores": features,
                    "constraint_coverage": constraint_coverage,
                    "role_fit": role_fit,
                    "conflict_risk": conflict_risk,
                    "reranker": "multilingual_query_object_v3",
                }
            )
        )
    ranked.sort(
        key=lambda item: (
            item.priority_tier is not PriorityTier.PROTECTED,
            -item.score,
            -item.constraint_coverage,
            item.page_start or 0,
            item.source_id,
        )
    )
    return ranked[:limit]


def select_primary_v3(
    candidates: list[SourceCandidate],
    request: TextbookSearchRequest,
    *,
    limit: int,
) -> SelectionDecision:
    """Greedy constrained set selection with a real marginal-gain stop."""

    plan = request.retrieval_plan_v3
    if plan is None:
        legacy_selected = select_primary(
            candidates,
            allowed_types=request.object_types,
            limit=limit,
            mode=request.retrieval_mode,
        )
        return SelectionDecision(
            selected=legacy_selected,
            rejected=[value for value in candidates if value not in legacy_selected],
            stop_reason="legacy_top_k",
            confidence=1.0 if legacy_selected else 0.0,
            status=ResolutionStatus.RESOLVED if legacy_selected else ResolutionStatus.UNRESOLVED,
        )
    maximum = min(limit, plan.primary_range[1])
    minimum = min(maximum, plan.primary_range[0])
    eligible = [
        value
        for value in candidates
        if value.role_fit != "reject"
        and value.conflict_risk < 0.8
        and (not plan.target_object_types or value.object_type in plan.target_object_types)
        and (value.priority_tier is PriorityTier.PROTECTED or value.score >= 42.0)
    ]
    selected: list[SourceCandidate] = []
    gains: dict[str, float] = {}
    stop_reason = "candidate_exhausted"
    while eligible and len(selected) < maximum:
        scored: list[tuple[float, SourceCandidate]] = []
        for candidate in eligible:
            relevance = max(0.0, candidate.score / 100.0)
            coverage_gain = _new_role_coverage(candidate, selected)
            redundancy = max((_candidate_similarity(candidate, item) for item in selected), default=0.0)
            context_cost = min(1.0, len(candidate.preview) / 4000.0)
            gain = (
                relevance
                + 0.15 * coverage_gain
                - 0.35 * redundancy
                - 0.12 * candidate.conflict_risk
                - 0.08 * context_cost
            )
            scored.append((gain, candidate))
        gain, best = max(scored, key=lambda value: (value[0], value[1].score))
        key = best.object_id or best.block_id or best.source_id
        gains[key] = gain
        if len(selected) >= minimum and gain < 0.50:
            stop_reason = "marginal_gain_below_0.08"
            break
        selected.append(best)
        eligible.remove(best)
    rejected = [
        value.model_copy(update={"rejection_reason": _rejection_reason(value, selected)})
        for value in candidates
        if value not in selected
    ]
    if not selected:
        status = ResolutionStatus.UNRESOLVED
        confidence = 0.0
        stop_reason = "no_candidate_passed_constraints"
    else:
        top = selected[0].score
        runner_up = next((value.score for value in candidates if value not in selected[:1]), 0.0)
        margin = max(0.0, top - runner_up)
        agreement = selected[0].constraint_coverage
        confidence = min(1.0, 0.45 * min(1.0, top / 100.0) + 0.30 * min(1.0, margin / 20.0) + 0.25 * agreement)
        status = ResolutionStatus.RESOLVED if confidence >= 0.55 else ResolutionStatus.AMBIGUOUS
        if status is ResolutionStatus.AMBIGUOUS:
            stop_reason = "low_confidence_or_margin"
            tentative = list(selected)
            selected = []
            rejected = [
                value.model_copy(
                    update={
                        "rejection_reason": "low_confidence"
                        if value in tentative
                        else _rejection_reason(value, tentative)
                    }
                )
                for value in candidates
            ]
    return SelectionDecision(
        selected=selected,
        rejected=rejected,
        marginal_gains=gains,
        stop_reason=stop_reason,
        confidence=confidence,
        status=status,
    )


def _evidence_tier(candidate: SourceCandidate) -> EvidenceTier:
    if candidate.source_type in {SourceType.EXACT_LABEL, SourceType.USER_QUOTE}:
        return EvidenceTier.EXACT
    if candidate.source_type is SourceType.TERM_DICTIONARY:
        return EvidenceTier.VERIFIED
    if candidate.confidence == "medium" or candidate.source_type in {SourceType.FTS, SourceType.RELATION}:
        return EvidenceTier.MEDIUM
    return EvidenceTier.WEAK


def _query_intent_boost(query: str, candidate: SourceCandidate) -> float:
    lower_query = query.lower()
    if not any(cue in lower_query for cue in _UNDERSTANDING_CUES):
        return 0.0
    lower_preview = candidate.preview.lower().replace("ﬁ", "fi").replace("ﬂ", "fl")
    boost = 0.0
    if any(cue in lower_preview for cue in _DEFINITION_CUES):
        boost += 35.0
    if candidate.object_type in {"definition", "example"}:
        boost += 8.0
    if candidate.object_type == "exercise":
        boost -= 12.0
    return boost


def _term_units(value: str) -> set[str]:
    normalized = "".join(char.casefold() if char.isalnum() else " " for char in value)
    tokens = {token for token in normalized.split() if len(token) >= 2}
    han = "".join(char for char in normalized if "\u3400" <= char <= "\u9fff")
    tokens.update(han[index : index + 2] for index in range(max(0, len(han) - 1)))
    return tokens


def _jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left and right else 0.0


def _constraint_coverage(plan: RetrievalPlanV3, candidate: SourceCandidate, candidate_terms: set[str]) -> float:
    if not plan.required_constraints:
        return 1.0
    type_constraints = [
        constraint.partition(":")[2]
        for constraint in plan.required_constraints
        if constraint.startswith("object_type:")
    ]
    other_constraints = [
        constraint for constraint in plan.required_constraints if not constraint.startswith("object_type:")
    ]
    matched = int(bool(type_constraints) and candidate.object_type in type_constraints)
    total = int(bool(type_constraints))
    for constraint in other_constraints:
        kind, _, value = constraint.partition(":")
        if kind == "anchor":
            matched += _jaccard(_term_units(value), candidate_terms) > 0.0
        else:
            matched += _jaccard(_term_units(constraint), candidate_terms) > 0.0
        total += 1
    return matched / total


def _conflict_risk(plan: RetrievalPlanV3, candidate: SourceCandidate, candidate_terms: set[str]) -> float:
    risks = 0.0
    checks = 0
    for constraint in plan.negative_constraints:
        checks += 1
        kind, _, value = constraint.partition(":")
        if constraint == "object_type:theorem_without_proof":
            if candidate.object_type in {"theorem", "lemma", "proposition", "corollary"}:
                return 1.0
        elif kind == "object_type":
            if candidate.object_type == value:
                return 1.0
        elif constraint == "unanchored_relation":
            risks += candidate.source_type is SourceType.RELATION and not plan.anchor_references
        elif constraint == "duplicate_example":
            checks -= 1  # set-level constraint, handled by the selector
        elif value:
            risks += _jaccard(_term_units(value), candidate_terms) > 0.5
    return min(1.0, risks / max(1, checks))


def _role_fit(plan: RetrievalPlanV3, candidate: SourceCandidate) -> str:
    roles = set(candidate.query_role_scores)
    if "contrast" in roles or "counterexample" in roles:
        return "contrast"
    if candidate.source_type is SourceType.RELATION or candidate.object_type == "definition":
        return "support" if "primary" not in plan.desired_roles else "primary"
    return "primary"


def _new_role_coverage(candidate: SourceCandidate, selected: list[SourceCandidate]) -> float:
    covered = {item.role_fit for item in selected}
    covered.update(role for item in selected for role in item.query_role_scores)
    roles = {candidate.role_fit, *candidate.query_role_scores}
    return float(bool(roles - covered))


def _candidate_similarity(left: SourceCandidate, right: SourceCandidate) -> float:
    if left.object_id and left.object_id == right.object_id:
        return 1.0
    return _jaccard(_term_units(left.preview), _term_units(right.preview))


def _rejection_reason(candidate: SourceCandidate, selected: list[SourceCandidate]) -> str:
    if candidate.role_fit == "reject" or candidate.conflict_risk >= 0.8:
        return "negative_constraint"
    if candidate.score < 42.0 and candidate.priority_tier is not PriorityTier.PROTECTED:
        return "below_relevance_threshold"
    if any(_candidate_similarity(candidate, item) >= 0.75 for item in selected):
        return "redundant"
    return "marginal_gain_or_budget"
