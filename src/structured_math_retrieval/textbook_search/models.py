"""Stable contracts for textbook search, selective hydration, and learning state."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class RetrievalMode(StrEnum):
    NONE = "none"

    EXACT_REFERENCE = "exact_reference"

    SIMILAR_EXAMPLES = "similar_examples"

    RELATED_THEOREMS = "related_theorems"

    SIMILAR_PROOFS = "similar_proofs"

    DEPENDENCY_LOOKUP = "dependency_lookup"

    BROAD_DISCOVERY = "broad_discovery"


class RetrievalProfile(StrEnum):
    LEXICAL = "lexical"
    DEFAULT = "default"

    AI_FTS = "ai_fts"

    SEMANTIC_ONLY = "semantic_only"

    V3 = "v3"


class SourceType(StrEnum):
    EXACT_LABEL = "exact_label"

    FOCUS = "focus"

    WORKING_SET = "working_set"

    FTS = "fts"

    STRUCTURE = "structure"

    SEMANTIC = "semantic"

    USER_QUOTE = "user_quote"

    TERM_DICTIONARY = "term_dictionary"

    RELATION = "relation"


class ResolutionStatus(StrEnum):
    NOT_REQUESTED = "not_requested"

    RESOLVED = "resolved"

    AMBIGUOUS = "ambiguous"

    UNRESOLVED = "unresolved"


class IndexState(StrEnum):
    READY = "ready"

    BUILDING = "building"

    STALE = "stale"

    MISSING = "missing"

    FAILED = "failed"

    NOT_CONFIGURED = "not_configured"


class ContextRepresentation(StrEnum):
    FULL = "full"

    COMPACT = "compact"


class ObjectRole(StrEnum):
    PRIMARY = "primary"

    DEPENDENCY = "dependency"

    SUPPLEMENTAL = "supplemental"


class PriorityTier(StrEnum):
    PROTECTED = "protected"

    ORDINARY = "ordinary"


class EvidenceTier(StrEnum):
    EXACT = "exact"

    VERIFIED = "verified"

    MEDIUM = "medium"

    WEAK = "weak"


class TermQualityStatus(StrEnum):
    UNASSESSED = "unassessed"

    PASS = "pass"

    WARN = "warn"

    FAIL = "fail"


class RetrievalEventType(StrEnum):
    RETRIEVED = "retrieved"

    SELECTED = "selected"

    INJECTED = "injected"

    CITED_BY_TUTOR = "cited_by_tutor"

    USER_ENGAGED = "user_engaged"

    USER_CONFIRMED = "user_confirmed"


class ContextNeedType(StrEnum):
    MISSING_DEFINITION = "missing_definition"

    MISSING_THEOREM = "missing_theorem"

    MISSING_PROOF_TARGET = "missing_proof_target"

    SOURCE_AMBIGUITY = "source_ambiguity"

    INSUFFICIENT_EXAMPLE_DIVERSITY = "insufficient_example_diversity"


class MasteryLevel(StrEnum):
    UNKNOWN = "unknown"

    LEARNING = "learning"

    SHAKY = "shaky"

    MASTERED = "mastered"


class CountRange(BaseModel):
    minimum: int

    maximum: int


class SemanticQueryRole(StrEnum):
    DIRECT_MATCH = "direct_match"

    MECHANISM = "mechanism"

    CONDITIONS_CONCLUSION = "conditions_conclusion"

    CONTRAST = "contrast"

    COUNTEREXAMPLE = "counterexample"

    PROOF_TECHNIQUE = "proof_technique"


class SemanticQuery(BaseModel):
    text: str = Field(min_length=1, max_length=1000)

    role: SemanticQueryRole = SemanticQueryRole.DIRECT_MATCH

    object_types: list[str] = Field(default_factory=list)

    weight: float = Field(default=1.0, gt=0.0, le=2.0)


class RetrievalScope(BaseModel):
    book_id: str

    chapter_ids: list[str] = Field(default_factory=list)

    section_ids: list[str] = Field(default_factory=list)

    max_relation_hops: int = Field(default=0, ge=0, le=1)


class RetrievalPlanV3(BaseModel):
    """Auditable intent contract. It describes what to retrieve, never the answer."""

    schema_version: str = "v3.0"

    should_retrieve: bool

    mode: RetrievalMode

    anchor_references: list[str] = Field(default_factory=list)

    target_object_types: list[str] = Field(default_factory=list)

    target_concepts: list[str] = Field(default_factory=list)

    relation_intents: list[str] = Field(default_factory=list)

    semantic_queries: list[SemanticQuery] = Field(default_factory=list, max_length=3)

    lexical_fallback_terms: list[str] = Field(default_factory=list)

    required_constraints: list[str] = Field(default_factory=list)

    negative_constraints: list[str] = Field(default_factory=list)

    scope: RetrievalScope

    desired_roles: list[str] = Field(default_factory=lambda: ["primary"])

    primary_range: tuple[int, int] = (1, 1)

    support_range: tuple[int, int] = (0, 0)

    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    ambiguity_reasons: list[str] = Field(default_factory=list)

    stop_condition: str = "stop_when_marginal_gain_is_non_positive"

    @model_validator(mode="after")
    def validate_ranges(self) -> RetrievalPlanV3:

        for name, value in (("primary_range", self.primary_range), ("support_range", self.support_range)):
            if value[0] < 0 or value[1] < value[0]:
                raise ValueError(f"invalid {name}: {value}")

        if self.should_retrieve and self.mode is not RetrievalMode.EXACT_REFERENCE and not self.semantic_queries:
            raise ValueError("non-exact retrieval plan requires at least one semantic query")

        return self


class RetrievalPolicy(BaseModel):
    candidate_k: CountRange

    rerank_k: CountRange

    active_k: CountRange

    primary_object_types: list[str] = Field(default_factory=list)

    dependency_compact_k: int = 2

    dependency_full_k: int = 0


class TextbookSearchRequest(BaseModel):
    session_id: str

    book_id: str

    chapter_id: str | None = None

    user_message: str

    should_retrieve: bool

    retrieval_mode: RetrievalMode

    focus_ref: str | None = None

    target_references: list[str] = Field(default_factory=list)

    user_quotes: list[str] = Field(default_factory=list)

    object_types: list[str] = Field(default_factory=list)

    lexical_terms: list[str] = Field(default_factory=list)

    semantic_query: str = ""

    reason_codes: list[str] = Field(default_factory=list)

    user_language: str = "unknown"

    book_language: str = "unknown"

    matched_terms: list[str] = Field(default_factory=list)

    anchored_section_ids: list[str] = Field(default_factory=list)

    planner_used: bool = False

    triage_used: bool = False

    keyword_ai_used: bool = False

    term_resolutions: list[TermResolution] = Field(default_factory=list)

    relation_intents: list[RelationIntent] = Field(default_factory=list)

    retrieval_plan_v3: RetrievalPlanV3 | None = None


class TermResolution(BaseModel):
    user_term: str

    textbook_term: str

    source: str

    verified: bool = False

    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class RelationIntent(BaseModel):
    relation_type: str

    direction: str = "forward"

    source_term: str | None = None

    target_term: str | None = None


class ContextNeed(BaseModel):
    need_type: ContextNeedType

    term: str | None = None

    reference: str | None = None

    reason: str


class QueryTriage(BaseModel):
    needs_full_planner: bool

    should_retrieve_hint: bool

    reason_codes: list[str] = Field(default_factory=list)


class FullPlannerOutput(BaseModel):
    should_retrieve: bool

    retrieval_mode: RetrievalMode

    user_terms: list[str] = Field(default_factory=list)

    book_language_terms: list[str] = Field(default_factory=list)

    relation_intents: list[str] = Field(default_factory=list)

    object_types: list[str] = Field(default_factory=list)

    target_references: list[str] = Field(default_factory=list)

    target_section_ids: list[str] = Field(default_factory=list)

    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    reason_codes: list[str] = Field(default_factory=list)

    semantic_queries: list[SemanticQuery] = Field(default_factory=list, max_length=3)

    required_constraints: list[str] = Field(default_factory=list)

    negative_constraints: list[str] = Field(default_factory=list)

    desired_roles: list[str] = Field(default_factory=list)

    primary_range: tuple[int, int] | None = None

    support_range: tuple[int, int] | None = None

    ambiguity_reasons: list[str] = Field(default_factory=list)

    stop_condition: str | None = None


class AiFtsPlannerOutput(FullPlannerOutput):
    @model_validator(mode="after")
    def require_searchable_terms(self) -> AiFtsPlannerOutput:

        if not any(value.strip() for value in [*self.book_language_terms, *self.user_terms]):
            raise ValueError("full Query Planner must provide FTS keywords")

        return self


class CrossLanguageTerms(BaseModel):
    book_language_terms: list[str] = Field(min_length=1)


class SourceCandidate(BaseModel):
    source_id: str

    source_type: SourceType

    block_id: str | None = None

    chunk_id: str | None = None

    object_id: str | None = None

    object_type: str = "unknown"

    label: str | None = None

    page_start: int | None = None

    order_index: int | None = None

    heading_path: list[str] = Field(default_factory=list)

    score: float = 0.0

    confidence: str = "medium"

    preview: str = ""

    reasons: list[str] = Field(default_factory=list)

    priority_tier: PriorityTier = PriorityTier.ORDINARY

    evidence_tier: EvidenceTier = EvidenceTier.WEAK

    feature_scores: dict[str, float] = Field(default_factory=dict)

    channel_scores: dict[str, float] = Field(default_factory=dict)

    query_role_scores: dict[str, float] = Field(default_factory=dict)

    matched_source_types: list[SourceType] = Field(default_factory=list)

    constraint_coverage: float = Field(default=0.0, ge=0.0, le=1.0)

    role_fit: str = "primary"

    conflict_risk: float = Field(default=0.0, ge=0.0, le=1.0)

    boundary_confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    reranker: str = "static_v2"

    channel_rank: int | None = None

    rejection_reason: str | None = None


class SelectionDecision(BaseModel):
    selected: list[SourceCandidate] = Field(default_factory=list)

    rejected: list[SourceCandidate] = Field(default_factory=list)

    marginal_gains: dict[str, float] = Field(default_factory=dict)

    stop_reason: str

    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    status: ResolutionStatus


class RerankItemScore(BaseModel):
    object_id: str

    direct_relevance: float = Field(ge=0.0, le=1.0)

    constraint_coverage: float = Field(ge=0.0, le=1.0)

    role_fit: Literal["primary", "support", "contrast", "reject"]

    conflict_risk: float = Field(ge=0.0, le=1.0)

    reason_code: str

    @field_validator("direct_relevance", "conflict_risk", mode="before")
    @classmethod
    def normalize_score_levels(cls, value: object) -> object:

        if isinstance(value, str):
            return {"none": 0.0, "low": 0.25, "medium": 0.6, "high": 0.95}.get(value.casefold(), value)

        return value

    @field_validator("constraint_coverage", mode="before")
    @classmethod
    def normalize_coverage_levels(cls, value: object) -> object:

        if isinstance(value, str):
            return {"none": 0.0, "partial": 0.5, "full": 1.0}.get(value.casefold(), value)

        return value


class ListwiseRerankOutput(BaseModel):
    items: list[RerankItemScore] = Field(min_length=1, max_length=8)

    @model_validator(mode="before")
    @classmethod
    def normalize_common_listwise_shapes(cls, value: object) -> object:

        if not isinstance(value, dict) or "items" in value:
            return value

        raw_items = (
            value.get("ranked_candidates")
            or value.get("results")
            or value.get("reranked")
            or value.get("candidates")
            or value.get("rankings")
        )

        if not isinstance(raw_items, list):
            return value

        normalized: list[dict[str, object]] = []

        for raw in raw_items:
            if not isinstance(raw, dict) or not raw.get("object_id"):
                continue

            score_value = raw.get("score", raw.get("direct_relevance", 0.5))

            score = float(score_value) if isinstance(score_value, int | float) else 0.5

            if score > 1.0:
                score /= 100.0

            role = raw.get("role_fit", raw.get("role", "primary"))

            if role not in {"primary", "support", "contrast", "reject"}:
                role = "primary"

            normalized.append(
                {
                    "object_id": raw["object_id"],
                    "direct_relevance": max(0.0, min(1.0, score)),
                    "constraint_coverage": raw.get("constraint_coverage", max(0.0, min(1.0, score))),
                    "role_fit": role,
                    "conflict_risk": raw.get("conflict_risk", 0.0),
                    "reason_code": raw.get("reason_code", "normalized_alternative_shape"),
                }
            )

        return {"items": normalized}


class ContextObject(BaseModel):
    source_id: str

    block_id: str | None = None

    object_id: str | None = None

    source_block_ids: list[str] = Field(default_factory=list)

    source_type: SourceType

    object_type: str

    label: str | None = None

    page_start: int | None = None

    heading_path: list[str] = Field(default_factory=list)

    representation: ContextRepresentation = ContextRepresentation.FULL

    role: ObjectRole = ObjectRole.PRIMARY

    why_needed: str | None = None

    compact_strategy: str | None = None

    text: str


class WorkingSetItem(BaseModel):
    source_id: str

    block_id: str | None = None

    object_id: str | None = None

    label: str | None = None

    object_type: str

    page_start: int | None = None

    heading_path: list[str] = Field(default_factory=list)

    role: str = "support"

    event_state: RetrievalEventType = RetrievalEventType.INJECTED


class CurrentLearningState(BaseModel):
    book_id: str

    chapter_id: str | None = None

    section_id: str | None = None

    section_title: str | None = None

    focus_source_id: str | None = None

    focus_object_id: str | None = None

    focus_block_id: str | None = None

    focus_label: str | None = None

    active_knowledge_points: list[str] = Field(default_factory=list)

    mastery: dict[str, MasteryLevel] = Field(default_factory=dict)

    working_set: list[WorkingSetItem] = Field(default_factory=list)

    recent_source_ids: list[str] = Field(default_factory=list)

    support_object_ids: list[str] = Field(default_factory=list)

    recently_dismissed_object_ids: list[str] = Field(default_factory=list)

    last_resolved_reference: str | None = None


class SearchContext(BaseModel):
    request: TextbookSearchRequest

    policy: RetrievalPolicy

    resolution_status: ResolutionStatus

    primary_objects: list[ContextObject] = Field(default_factory=list)

    supporting_dependencies: list[ContextObject] = Field(default_factory=list)

    supplemental_objects: list[ContextObject] = Field(default_factory=list)

    available_candidates: list[SourceCandidate] = Field(default_factory=list)

    rendered_context: str = ""

    index_state: IndexState = IndexState.NOT_CONFIGURED

    warnings: list[str] = Field(default_factory=list)

    candidate_count: int = 0

    rerank_count: int = 0

    active_count: int = 0

    primary_count: int = 0

    dependency_count: int = 0

    supplemental_count: int = 0

    retrieval_run_id: str | None = None

    retrieval_profile: RetrievalProfile = RetrievalProfile.DEFAULT

    threshold_version: str = "v1.5"

    index_versions: dict[str, str] = Field(default_factory=dict)

    trace_summary: dict[str, object] = Field(default_factory=dict)

    learning_state: CurrentLearningState
