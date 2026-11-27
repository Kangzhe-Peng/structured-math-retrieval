"""Retrieval budgets. Ranges are evidence-informed ceilings, not fill targets."""

from structured_math_retrieval.textbook_search.models import CountRange, RetrievalMode, RetrievalPolicy

_POLICIES = {
    RetrievalMode.SIMILAR_EXAMPLES: ((20, 30), (5, 6), (3, 3), ["example", "exercise"]),
    RetrievalMode.RELATED_THEOREMS: ((10, 20), (4, 5), (1, 2), ["theorem", "lemma", "proposition", "corollary"]),
    RetrievalMode.SIMILAR_PROOFS: ((10, 15), (3, 4), (1, 2), ["proof"]),
    RetrievalMode.DEPENDENCY_LOOKUP: ((5, 10), (3, 4), (1, 2), ["definition", "theorem", "lemma"]),
    RetrievalMode.EXACT_REFERENCE: ((1, 10), (1, 1), (1, 1), []),
    RetrievalMode.BROAD_DISCOVERY: ((10, 20), (4, 6), (1, 3), []),
    RetrievalMode.NONE: ((0, 0), (0, 0), (0, 0), []),
}


def policy_for(mode: RetrievalMode) -> RetrievalPolicy:
    candidate, rerank, active, types = _POLICIES[mode]
    return RetrievalPolicy(
        candidate_k=CountRange(minimum=candidate[0], maximum=candidate[1]),
        rerank_k=CountRange(minimum=rerank[0], maximum=rerank[1]),
        active_k=CountRange(minimum=active[0], maximum=active[1]),
        primary_object_types=types,
    )


def policy_for_v3(mode: RetrievalMode) -> RetrievalPolicy:
    """Frozen v3 experiment starting points; maxima remain ceilings, not fill targets."""

    policies = {
        RetrievalMode.SIMILAR_EXAMPLES: (32, 12, 3, ["example", "exercise"]),
        RetrievalMode.RELATED_THEOREMS: (32, 12, 2, ["theorem", "lemma", "proposition", "corollary"]),
        RetrievalMode.SIMILAR_PROOFS: (32, 12, 2, ["proof"]),
        RetrievalMode.DEPENDENCY_LOOKUP: (16, 8, 2, ["definition", "theorem", "lemma"]),
        RetrievalMode.EXACT_REFERENCE: (10, 8, 1, []),
        RetrievalMode.BROAD_DISCOVERY: (32, 12, 3, []),
        RetrievalMode.NONE: (0, 0, 0, []),
    }
    candidate, rerank, active, types = policies[mode]
    return RetrievalPolicy(
        candidate_k=CountRange(minimum=min(candidate, 8), maximum=candidate),
        rerank_k=CountRange(minimum=min(rerank, 4), maximum=rerank),
        active_k=CountRange(minimum=0 if mode is RetrievalMode.NONE else 1, maximum=active),
        primary_object_types=types,
    )
