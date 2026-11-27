"""Rule floor plus language-aware fast triage and structured query planning."""

from __future__ import annotations

import json
import re

from structured_math_retrieval.db.schema import MathTerm
from structured_math_retrieval.providers.base import GenerateRequest, Provider
from structured_math_retrieval.retrieval.label_parser import parse_label
from structured_math_retrieval.textbook_search.models import (
    AiFtsPlannerOutput,
    CrossLanguageTerms,
    FullPlannerOutput,
    QueryTriage,
    RelationIntent,
    RetrievalMode,
    RetrievalPlanV3,
    RetrievalScope,
    SemanticQuery,
    SemanticQueryRole,
    TermResolution,
    TextbookSearchRequest,
)

_REFERENCE = re.compile(
    r"(?:定理|引理|命题|推论|定义|例题|例子|例|习题|练习|theorem|lemma|proposition|corollary|definition|example|exercise)\s*\d+(?:\.\d+)+(?:-[a-z])?",
    re.IGNORECASE,
)
_SOURCE_CUES = (
    "教材",
    "课本",
    "书中",
    "书上",
    "原文",
    "原题",
    "文中",
    "这一页",
    "这段",
    "上面的例子",
    "textbook",
    "in the book",
)
_DEICTIC = ("这道题", "这个例子", "这个定理", "这个定义", "它", "这里", "上面")
_TYPE_WORDS = {
    "example": ("例子", "例题", "example"),
    "exercise": ("习题", "练习", "exercise", "problem"),
    "theorem": ("定理", "theorem"),
    "lemma": ("引理", "lemma"),
    "proof": ("证明", "proof"),
    "definition": ("定义", "definition"),
}
_STATEMENT_FAMILY = ("theorem", "lemma", "proposition", "corollary")
_STATEMENT_CUES = (
    "结论",
    "哪条结论",
    "什么结论",
    "哪个结论",
    "结构结论",
    "结构性结论",
    "结构描述",
    "判别",
    "criterion",
    "result",
)
_QUERY_FILLERS = (
    "课本里",
    "教材里",
    "书中",
    "请找",
    "请问",
    "有哪些",
    "有什么",
    "关于",
    "相关定理",
    "相关的",
    "类似的",
    "其他例子",
    "其他",
    "说了什么",
    "为什么",
)
_RELATION_RE = re.compile(
    r"(?:如何.{0,20}(?:推出|推导|证明)|(?:与|和).{0,30}(?:关系|联系)|哪些.{0,10}定理|"
    r"更换.{0,16}测度|what.*(?:relation|theorem)|derive.*from|imply)",
    re.IGNORECASE,
)
_LATIN_MATH_TERM = re.compile(
    r"[A-Za-z][A-Za-z\-–— ]{0,48}?(?:导数|定理|引理|公式|测度|theorem|lemma|measure|derivative)",
    re.IGNORECASE,
)
_CHINESE_MATH_TERM = re.compile(r"[\u4e00-\u9fff]{1,10}(?:定理|引理|公式|导数|测度)")


def build_search_request(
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
    text = user_message.strip()
    lower = text.lower()
    references = [match.group(0) for match in _REFERENCE.finditer(text)]
    for value in (target_reference, focus_ref):
        if value and value not in references:
            references.append(value)
    quotes = [line[1:].strip() for line in text.splitlines() if line.lstrip().startswith(">") and line[1:].strip()]
    object_types = [kind for kind, words in _TYPE_WORDS.items() if any(word in lower for word in words)]
    if any(cue in lower for cue in _STATEMENT_CUES):
        object_types = list(dict.fromkeys([*object_types, *_STATEMENT_FAMILY]))
    reasons: list[str] = []
    named_terms = extract_named_math_terms(text)

    if any(word in lower for word in ("类似证明", "相似证明", "similar proof")):
        mode = RetrievalMode.SIMILAR_PROOFS
        reasons.append("similar_proofs_requested")
    elif (
        any(word in lower for word in ("相关定理", "哪些定理", "什么定理", "related theorem"))
        or any(cue in lower for cue in _STATEMENT_CUES)
        or _RELATION_RE.search(text)
    ):
        mode = RetrievalMode.RELATED_THEOREMS
        reasons.append("relational_math_query")
    elif any(word in lower for word in ("类似", "相关的", "其他", "更多", "another", "similar")) and any(
        word in lower for word in (*_TYPE_WORDS["example"], *_TYPE_WORDS["exercise"])
    ):
        mode = RetrievalMode.SIMILAR_EXAMPLES
        reasons.append("similar_examples_requested")
    elif any(
        word in lower
        for word in (
            "前置",
            "依赖哪些",
            "依赖什么",
            "需要哪些定义",
            "必要条件",
            "prerequisite",
            "dependency",
        )
    ):
        mode = RetrievalMode.DEPENDENCY_LOOKUP
        reasons.append("dependency_lookup_requested")
    elif references:
        mode = RetrievalMode.EXACT_REFERENCE
        reasons.append("explicit_reference")
    elif any(cue in lower for cue in _DEICTIC) and working_focus_label:
        mode = RetrievalMode.EXACT_REFERENCE
        references.append(working_focus_label)
        reasons.append("working_set_reference")
    elif any(cue in lower for cue in _SOURCE_CUES) or source_requirement in {
        "textbook_required",
        "exact_passage_required",
    }:
        mode = RetrievalMode.BROAD_DISCOVERY
        reasons.append("textbook_source_requested")
    elif named_terms:
        mode = RetrievalMode.BROAD_DISCOVERY
        reasons.append("named_math_term")
    else:
        mode = RetrievalMode.NONE
        reasons.append("no_textbook_retrieval_signal")

    lexical_terms: list[str] = []
    for ref in references:
        parsed = parse_label(ref.rsplit("-", 1)[0])
        if parsed.canonical_label:
            lexical_terms.append(parsed.canonical_label)
    lexical_terms.extend(re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text))
    lexical_terms.extend(named_terms)
    chinese_query = text
    for filler in (*_QUERY_FILLERS, *_SOURCE_CUES):
        chinese_query = chinese_query.replace(filler, " ")
    for words in _TYPE_WORDS.values():
        for word in words:
            chinese_query = chinese_query.replace(word, " ")
    lexical_terms.extend(
        term.removesuffix("的")
        for term in re.findall(r"[\u4e00-\u9fff]{2,12}", chinese_query)
        if len(term.removesuffix("的")) >= 2
    )
    lexical_terms = list(dict.fromkeys(term for term in lexical_terms if term.lower() not in {"the", "and", "what"}))
    request = TextbookSearchRequest(
        session_id=session_id,
        book_id=book_id,
        chapter_id=chapter_id,
        user_message=text,
        should_retrieve=mode is not RetrievalMode.NONE,
        retrieval_mode=mode,
        focus_ref=focus_ref,
        target_references=references,
        user_quotes=quotes,
        object_types=object_types,
        lexical_terms=lexical_terms,
        semantic_query=text,
        reason_codes=reasons,
        user_language=detect_query_language(text),
    )
    return request.model_copy(update={"retrieval_plan_v3": build_retrieval_plan_v3(request)})


def build_retrieval_plan_v3(
    request: TextbookSearchRequest,
    *,
    semantic_queries: list[SemanticQuery] | None = None,
    required_constraints: list[str] | None = None,
    negative_constraints: list[str] | None = None,
    desired_roles: list[str] | None = None,
    primary_range: tuple[int, int] | None = None,
    support_range: tuple[int, int] | None = None,
    confidence: float | None = None,
    ambiguity_reasons: list[str] | None = None,
    stop_condition: str | None = None,
) -> RetrievalPlanV3:
    """Build the safe deterministic floor for Planner v3.

    Model output may enrich this contract, but cannot remove explicit references,
    object-type constraints, or a rule-floor retrieval requirement.
    """

    mode = request.retrieval_mode
    ranges = {
        RetrievalMode.NONE: ((0, 0), (0, 0)),
        RetrievalMode.EXACT_REFERENCE: ((1, 1), (0, 1)),
        RetrievalMode.SIMILAR_EXAMPLES: ((1, 3), (0, 1)),
        RetrievalMode.RELATED_THEOREMS: ((1, 2), (0, 2)),
        RetrievalMode.SIMILAR_PROOFS: ((1, 2), (0, 2)),
        RetrievalMode.DEPENDENCY_LOOKUP: ((1, 2), (0, 2)),
        RetrievalMode.BROAD_DISCOVERY: ((1, 3), (0, 2)),
    }
    default_primary, default_support = ranges[mode]
    default_primary = _requested_primary_range(request.user_message, mode, default_primary)
    concepts = list(dict.fromkeys([*request.matched_terms, *request.lexical_terms]))[:12]
    queries = semantic_queries or _default_semantic_queries(request, concepts)
    required = list(required_constraints or [])
    required.extend(f"object_type:{value}" for value in request.object_types)
    required.extend(f"anchor:{value}" for value in request.target_references)
    negative = list(negative_constraints or [])
    if mode is RetrievalMode.RELATED_THEOREMS:
        negative.extend(["object_type:exercise", "object_type:proof"])
    elif mode is RetrievalMode.SIMILAR_PROOFS:
        negative.extend(["object_type:theorem_without_proof", "object_type:exercise"])
    elif mode is RetrievalMode.SIMILAR_EXAMPLES:
        negative.append("duplicate_example")
    elif mode is RetrievalMode.DEPENDENCY_LOOKUP:
        negative.extend(["relation_hops:>1", "unanchored_relation"])
    roles = desired_roles or (["primary", "contrast"] if mode is RetrievalMode.SIMILAR_EXAMPLES else ["primary"])
    return RetrievalPlanV3(
        should_retrieve=request.should_retrieve,
        mode=mode,
        anchor_references=list(request.target_references),
        target_object_types=list(request.object_types),
        target_concepts=concepts,
        relation_intents=[value.relation_type for value in request.relation_intents],
        semantic_queries=queries[:3],
        lexical_fallback_terms=list(request.lexical_terms),
        required_constraints=list(dict.fromkeys(required)),
        negative_constraints=list(dict.fromkeys(negative)),
        scope=RetrievalScope(
            book_id=request.book_id,
            chapter_ids=[request.chapter_id] if request.chapter_id else [],
            section_ids=list(request.anchored_section_ids),
            max_relation_hops=1 if mode is RetrievalMode.DEPENDENCY_LOOKUP else 0,
        ),
        desired_roles=list(dict.fromkeys(roles)),
        primary_range=primary_range or default_primary,
        support_range=support_range or default_support,
        confidence=confidence if confidence is not None else (0.95 if mode is RetrievalMode.EXACT_REFERENCE else 0.65),
        ambiguity_reasons=list(ambiguity_reasons or []),
        stop_condition=stop_condition or "stop_when_marginal_gain_below_0.08",
    )


def _default_semantic_queries(request: TextbookSearchRequest, concepts: list[str]) -> list[SemanticQuery]:
    if not request.should_retrieve or request.retrieval_mode is RetrievalMode.EXACT_REFERENCE:
        return []
    direct = request.semantic_query.strip() or request.user_message.strip()
    queries = [
        SemanticQuery(
            text=direct,
            role=SemanticQueryRole.DIRECT_MATCH,
            object_types=list(request.object_types),
            weight=1.0,
        )
    ]
    if request.retrieval_mode is RetrievalMode.RELATED_THEOREMS and concepts:
        queries.append(
            SemanticQuery(
                text=" ".join([*concepts[:6], "conditions conclusion theorem"]),
                role=SemanticQueryRole.CONDITIONS_CONCLUSION,
                object_types=list(request.object_types),
                weight=0.9,
            )
        )
    elif request.retrieval_mode is RetrievalMode.SIMILAR_PROOFS and concepts:
        queries.append(
            SemanticQuery(
                text=" ".join([*concepts[:6], "proof method key technique"]),
                role=SemanticQueryRole.PROOF_TECHNIQUE,
                object_types=["proof"],
                weight=0.9,
            )
        )
    elif request.retrieval_mode is RetrievalMode.SIMILAR_EXAMPLES and concepts:
        queries.append(
            SemanticQuery(
                text=" ".join([*concepts[:6], "contrasting example mechanism"]),
                role=SemanticQueryRole.CONTRAST,
                object_types=list(request.object_types),
                weight=0.8,
            )
        )
    return queries


def _requested_primary_range(query: str, mode: RetrievalMode, default: tuple[int, int]) -> tuple[int, int]:
    lower = query.casefold()
    explicit_singular = re.search(
        r"(?:是)?哪(?:一)?(?:个|条)(?:例子|例题|定理|引理|命题|推论|结论|定义)?",
        lower,
    ) or any(cue in lower for cue in ("有什么结论", "有什么定理", "what result", "which result"))
    singular_cues = ("一个", "哪个", "哪一个", "定位", "应当是哪", "which ", "locate ")
    plural_cues = ("哪些", "多个", "几个", "比较", "分别", "其他例子", "more ", "compare ")
    if explicit_singular:
        return (min(1, default[0]), min(1, default[1]))
    if any(cue in lower for cue in plural_cues):
        return default
    if any(cue in lower for cue in singular_cues):
        return (min(1, default[0]), min(1, default[1]))
    if mode is RetrievalMode.BROAD_DISCOVERY:
        return (1, 1)
    return default


def extract_named_math_terms(text: str) -> list[str]:
    terms = [match.group(0).strip() for match in _LATIN_MATH_TERM.finditer(text)]
    terms.extend(match.group(0).strip() for match in _CHINESE_MATH_TERM.finditer(text))
    cleaned: list[str] = []
    for term in terms:
        for prefix in ("通过", "使用", "利用", "关于", "哪些", "其他"):
            term = term.removeprefix(prefix)
        if len(term) >= 2:
            cleaned.append(term)
    return list(dict.fromkeys(cleaned))


def detect_query_language(text: str) -> str:
    han = sum("\u3400" <= char <= "\u9fff" for char in text)
    latin = sum(char.isascii() and char.isalpha() for char in text)
    if han == latin == 0:
        return "unknown"
    if han / (han + latin) >= 0.6:
        return "zh"
    if latin / (han + latin) >= 0.6:
        return "en"
    return "mixed"


class TextbookQueryCoordinator:
    """Combine immutable rule floor, term matches, fast triage, and full Planner."""

    def __init__(
        self,
        *,
        triage_provider: Provider | None = None,
        planner_provider: Provider | None = None,
    ) -> None:
        self._triage = triage_provider
        self._planner = planner_provider

    async def coordinate_v3(
        self,
        *,
        request: TextbookSearchRequest,
        book_language: str,
        term_matches: list[MathTerm],
    ) -> TextbookSearchRequest:
        """Low-latency Planner v3 rule floor used by the online retrieval path."""

        matched_terms = [term.canonical_term for term in term_matches]
        section_ids = list(dict.fromkeys(section for term in term_matches for section in (term.section_ids or [])))
        merged = request.model_copy(
            update={
                "book_language": book_language,
                "matched_terms": matched_terms,
                "anchored_section_ids": section_ids,
                "lexical_terms": list(dict.fromkeys([*request.lexical_terms, *matched_terms])),
                "should_retrieve": request.should_retrieve or bool(term_matches),
                "retrieval_mode": (
                    RetrievalMode.BROAD_DISCOVERY
                    if request.retrieval_mode is RetrievalMode.NONE and term_matches
                    else request.retrieval_mode
                ),
                "reason_codes": list(
                    dict.fromkeys(
                        [
                            *request.reason_codes,
                            *(("term_dictionary_match",) if term_matches else ()),
                            "deterministic_planner_v3",
                        ]
                    )
                ),
                "term_resolutions": [
                    TermResolution(
                        user_term=term.canonical_term,
                        textbook_term=term.canonical_term,
                        source="term_dictionary",
                        verified=True,
                        confidence=term.confidence,
                    )
                    for term in term_matches
                ],
            }
        )
        return merged.model_copy(update={"retrieval_plan_v3": build_retrieval_plan_v3(merged)})

    async def coordinate_ai_fts(
        self,
        *,
        request: TextbookSearchRequest,
        book_language: str,
        term_matches: list[MathTerm],
        outline: list[dict[str, str]],
    ) -> TextbookSearchRequest:
        """Force the full Query Planner, then use only its terms for FTS."""

        if self._planner is None:
            raise RuntimeError("AI + FTS retrieval requires the full Query Planner")
        matched_terms = [term.canonical_term for term in term_matches]
        plan = await self._call_planner(
            request,
            book_language,
            matched_terms,
            outline,
            require_fts_keywords=True,
        )
        if _cross_language(request.user_language, book_language) and not plan.book_language_terms:
            translated_terms = await self._repair_cross_language_terms(request, book_language)
            plan = plan.model_copy(update={"book_language_terms": translated_terms})
        keyword_source = plan.book_language_terms or plan.user_terms
        keywords = list(
            dict.fromkeys(value.strip() for value in keyword_source if value.strip() and len(value.strip()) <= 80)
        )
        if not keywords:
            raise ValueError("full Query Planner returned no AI + FTS keywords")
        planned = _merge_planner_output(
            request.model_copy(update={"book_language": book_language}),
            plan,
            outline,
        )
        return planned.model_copy(
            update={
                "should_retrieve": True,
                "lexical_terms": keywords,
                "keyword_ai_used": True,
                "reason_codes": list(
                    dict.fromkeys(
                        [
                            *planned.reason_codes,
                            "full_planner_ai_fts",
                        ]
                    )
                ),
            }
        )

    async def coordinate(
        self,
        *,
        request: TextbookSearchRequest,
        book_language: str,
        term_matches: list[MathTerm],
        outline: list[dict[str, str]],
    ) -> TextbookSearchRequest:
        matched_terms = [term.canonical_term for term in term_matches]
        section_ids = list(dict.fromkeys(section for term in term_matches for section in (term.section_ids or [])))
        lexical = list(dict.fromkeys([*request.lexical_terms, *matched_terms]))
        request = request.model_copy(
            update={
                "book_language": book_language,
                "matched_terms": matched_terms,
                "anchored_section_ids": section_ids,
                "lexical_terms": lexical,
                "should_retrieve": request.should_retrieve or bool(term_matches),
                "retrieval_mode": (
                    RetrievalMode.BROAD_DISCOVERY
                    if request.retrieval_mode is RetrievalMode.NONE and term_matches
                    else request.retrieval_mode
                ),
                "reason_codes": [
                    *request.reason_codes,
                    *(["term_dictionary_match"] if term_matches else []),
                ],
                "term_resolutions": [
                    TermResolution(
                        user_term=term.canonical_term,
                        textbook_term=term.canonical_term,
                        source="term_dictionary",
                        verified=True,
                        confidence=term.confidence,
                    )
                    for term in term_matches
                ],
            }
        )
        deterministic_complex = _requires_full_planner(request, term_matches)
        triage: QueryTriage | None = None
        if self._triage is not None:
            try:
                triage = await self._call_triage(request, book_language, matched_terms)
            except Exception:
                request = request.model_copy(
                    update={"triage_used": True, "reason_codes": [*request.reason_codes, "triage_failed"]}
                )
                deterministic_complex = True
            else:
                request = request.model_copy(
                    update={
                        "triage_used": True,
                        "reason_codes": [*request.reason_codes, *triage.reason_codes],
                    }
                )
        triage_conflict = triage is not None and triage.should_retrieve_hint != request.should_retrieve
        needs_planner = deterministic_complex or triage is None or triage.needs_full_planner or triage_conflict
        if not needs_planner or self._planner is None:
            return request
        try:
            plan = await self._call_planner(request, book_language, matched_terms, outline)
            if _cross_language(request.user_language, book_language) and not plan.book_language_terms:
                translated_terms = await self._repair_cross_language_terms(request, book_language)
                plan = plan.model_copy(
                    update={
                        "book_language_terms": translated_terms,
                        "reason_codes": [*plan.reason_codes, "cross_language_terms_repaired"],
                    }
                )
        except Exception:
            return request.model_copy(update={"reason_codes": [*request.reason_codes, "full_planner_failed"]})
        return _merge_planner_output(request, plan, outline)

    async def _repair_cross_language_terms(self, request: TextbookSearchRequest, book_language: str) -> list[str]:
        assert self._planner is not None
        result = await self._planner.generate(
            GenerateRequest(
                system_prompt=(
                    "你是跨语言教材检索词翻译器，不回答问题。提取用户问题中的核心数学名词，"
                    "翻译为指定教材语言。必须至少返回一个可直接用于教材全文检索的短语；"
                    "不得返回整句问题、解释、章节号或不存在的专名。只输出结构化结果。"
                ),
                user_prompt=json.dumps(
                    {
                        "query": request.user_message,
                        "user_language": request.user_language,
                        "book_language": book_language,
                    },
                    ensure_ascii=False,
                ),
                output_model=CrossLanguageTerms,
                temperature=0.0,
                purpose="textbook_query_translation",
            )
        )
        if not isinstance(result.parsed, CrossLanguageTerms):
            raise ValueError("invalid cross-language term output")
        terms = [term.strip() for term in result.parsed.book_language_terms if term.strip()]
        if not terms:
            raise ValueError("cross-language planner returned no textbook-language term")
        return terms

    async def _call_triage(
        self, request: TextbookSearchRequest, book_language: str, matched_terms: list[str]
    ) -> QueryTriage:
        assert self._triage is not None
        result = await self._triage.generate(
            GenerateRequest(
                system_prompt=(
                    "你是教材查询复杂度初筛器。只判断是否需要完整查询分析，以及问题是否提示需要检索教材。"
                    "关系型、多概念、跨语言、歧义或规则冲突需要完整分析。不得选择章节、定理或生成答案；"
                    "reason_codes 只能使用 relational、multiple_objects、cross_language、ambiguous、"
                    "rule_conflict、simple_exact。"
                ),
                user_prompt=json.dumps(
                    {
                        "query": request.user_message,
                        "user_language": request.user_language,
                        "book_language": book_language,
                        "rule_mode": request.retrieval_mode.value,
                        "rule_should_retrieve": request.should_retrieve,
                        "matched_terms": matched_terms,
                    },
                    ensure_ascii=False,
                ),
                output_model=QueryTriage,
                temperature=0.0,
                purpose="textbook_query_triage",
            )
        )
        if not isinstance(result.parsed, QueryTriage):
            raise ValueError("invalid triage output")
        return result.parsed

    async def _call_planner(
        self,
        request: TextbookSearchRequest,
        book_language: str,
        matched_terms: list[str],
        outline: list[dict[str, str]],
        *,
        require_fts_keywords: bool = False,
    ) -> FullPlannerOutput:
        assert self._planner is not None
        result = await self._planner.generate(
            GenerateRequest(
                system_prompt=(
                    "你是教材检索查询规划器。依据用户问题、规则下限、教材语言、已验证术语和目录生成检索计划。"
                    "规则已要求检索时不得取消。跨语言时把检索词翻译为教材语言，但不得捏造目录中的小节。"
                    "预算是上限；只规划与问题直接相关的对象。不要回答数学问题。"
                    + (
                        "本轮计划将直接驱动FTS：必须在book_language_terms中给出1到12个最可能出现在教材原文中的"
                        "短关键词或短语；仅当教材语言未知或混合时才可改填user_terms。"
                        "不得返回空关键词、整句问题、页码、章节号或对象编号。"
                        if require_fts_keywords
                        else ""
                    )
                ),
                user_prompt=json.dumps(
                    {
                        "query": request.user_message,
                        "user_language": request.user_language,
                        "book_language": book_language,
                        "rule_floor": request.model_dump(mode="json"),
                        "validated_terms": matched_terms,
                        "outline": outline[:200],
                    },
                    ensure_ascii=False,
                )[:16_000],
                output_model=AiFtsPlannerOutput if require_fts_keywords else FullPlannerOutput,
                temperature=0.0,
                purpose="textbook_query_plan",
            )
        )
        if not isinstance(result.parsed, FullPlannerOutput):
            raise ValueError("invalid planner output")
        return result.parsed


def _requires_full_planner(request: TextbookSearchRequest, matches: list[MathTerm]) -> bool:
    language_mismatch = _cross_language(request.user_language, request.book_language)
    return any(
        (
            bool(_RELATION_RE.search(request.user_message)),
            len(matches) > 1,
            language_mismatch,
            request.retrieval_mode is RetrievalMode.NONE,
            request.should_retrieve and not matches and not request.target_references,
        )
    )


def _cross_language(user_language: str, book_language: str) -> bool:
    return (
        user_language not in {"unknown", "mixed"}
        and book_language not in {"unknown", "mixed"}
        and user_language != book_language
    )


def _merge_planner_output(
    request: TextbookSearchRequest,
    plan: FullPlannerOutput,
    outline: list[dict[str, str]],
) -> TextbookSearchRequest:
    valid_sections = {item["section_id"] for item in outline if item.get("section_id")}
    sections = [section for section in plan.target_section_ids if section in valid_sections]
    should_retrieve = request.should_retrieve or plan.should_retrieve or bool(plan.book_language_terms)
    mode = request.retrieval_mode
    if mode is RetrievalMode.NONE or plan.retrieval_mode in {
        RetrievalMode.RELATED_THEOREMS,
        RetrievalMode.DEPENDENCY_LOOKUP,
        RetrievalMode.SIMILAR_PROOFS,
    }:
        mode = plan.retrieval_mode
    if mode is RetrievalMode.EXACT_REFERENCE and not (request.target_references or plan.target_references):
        mode = RetrievalMode.BROAD_DISCOVERY
    if mode is RetrievalMode.NONE and should_retrieve:
        mode = RetrievalMode.BROAD_DISCOVERY
    merged = request.model_copy(
        update={
            "should_retrieve": should_retrieve,
            "retrieval_mode": mode,
            "lexical_terms": list(dict.fromkeys([*request.lexical_terms, *plan.user_terms, *plan.book_language_terms])),
            "object_types": list(dict.fromkeys([*request.object_types, *plan.object_types])),
            "target_references": list(dict.fromkeys([*request.target_references, *plan.target_references])),
            "anchored_section_ids": list(dict.fromkeys([*request.anchored_section_ids, *sections])),
            "reason_codes": list(dict.fromkeys([*request.reason_codes, *plan.reason_codes, "full_planner_used"])),
            "planner_used": True,
            "term_resolutions": [
                *request.term_resolutions,
                *[
                    TermResolution(
                        user_term=user_term,
                        textbook_term=book_term,
                        source="planner",
                        verified=book_term in request.matched_terms,
                        confidence=plan.confidence,
                    )
                    for user_term, book_term in zip(
                        plan.user_terms or plan.book_language_terms,
                        plan.book_language_terms or plan.user_terms,
                        strict=False,
                    )
                ],
            ],
            "relation_intents": [
                RelationIntent(relation_type=value, direction="forward")
                for value in plan.relation_intents
                if value in {"uses", "defines", "illustrates", "proves", "prerequisite"}
            ],
        }
    )
    return merged.model_copy(
        update={
            "retrieval_plan_v3": build_retrieval_plan_v3(
                merged,
                semantic_queries=plan.semantic_queries or None,
                required_constraints=plan.required_constraints,
                negative_constraints=plan.negative_constraints,
                desired_roles=plan.desired_roles or None,
                primary_range=plan.primary_range,
                support_range=plan.support_range,
                confidence=plan.confidence,
                ambiguity_reasons=plan.ambiguity_reasons,
                stop_condition=plan.stop_condition,
            )
        }
    )
