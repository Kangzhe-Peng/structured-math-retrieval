from __future__ import annotations

from copy import deepcopy

from structured_math_retrieval.textbook_search.evaluation_authoring import (
    validate_authored_cases,
    validate_dataset_distribution,
)


def _case(
    ordinal: int,
    style: str,
    message: str,
    *,
    primary: str,
    section: str,
    targets: list[str] | None = None,
    distractors: list[str] | None = None,
    forbidden: list[str] | None = None,
    banned: list[str] | None = None,
) -> dict[str, object]:
    return {
        "ordinal": ordinal,
        "query_style": style,
        "user_message": message,
        "target_keywords": targets or [],
        "distractor_keywords": distractors or [],
        "banned_anchor_terms": banned or ["禁止锚点"],
        "expected_primary_object_ids": [primary],
        "acceptable_object_ids": [],
        "forbidden_object_ids": forbidden or [],
        "expected_dependency_ids": [],
        "expected_section_ids": [section],
        "evidence_block_ids": [f"block-{ordinal}"],
    }


def test_authored_case_validation_accepts_three_non_exact_chinese_styles() -> None:
    cases = [
        _case(
            1,
            "content_description",
            "哪一个结论说明递增集合序列的大小在取极限时与集合并保持一致？",
            primary="object-1",
            section="section-1",
            banned=["单调连续性"],
        ),
        _case(
            2,
            "keyword_topic",
            "教材中关于可测函数的关键结论是什么？",
            primary="object-2",
            section="section-2",
            targets=["可测函数"],
        ),
        _case(
            3,
            "multi_keyword_disambiguation",
            "在条件期望、时间平均和不变测度同时出现时，哪项结论最直接控制长期极限？",
            primary="object-3",
            section="section-3",
            targets=["时间平均", "不变测度"],
            distractors=["条件期望"],
            forbidden=["object-4"],
        ),
    ]
    assert (
        validate_authored_cases(
            cases,
            expected_styles={
                "content_description": 1,
                "keyword_topic": 1,
                "multi_keyword_disambiguation": 1,
            },
            valid_object_ids={"object-1", "object-2", "object-3", "object-4"},
            valid_block_ids={"block-1", "block-2", "block-3"},
        )
        == []
    )


def test_authored_case_validation_rejects_leaks_roles_and_missing_keywords() -> None:
    case = _case(
        1,
        "multi_keyword_disambiguation",
        "请查找定理 2.3 中关于时间平均的内容",
        primary="object-1",
        section="section-1",
        targets=["时间平均", "不变测度"],
        distractors=["条件期望"],
        forbidden=["object-1"],
        banned=["时间平均"],
    )
    errors = validate_authored_cases(
        [case],
        expected_styles={"multi_keyword_disambiguation": 1},
        valid_object_ids={"object-1"},
        valid_block_ids={"block-1"},
    )
    assert any("exact label leaked" in error for error in errors)
    assert any("banned anchor leaked" in error for error in errors)
    assert any("object roles overlap" in error for error in errors)
    assert any("declared keyword is absent" in error for error in errors)


def test_authored_case_validation_rejects_near_duplicates_and_bad_evidence() -> None:
    first = _case(
        1,
        "keyword_topic",
        "教材中关于弱收敛的主要结论是什么？",
        primary="object-1",
        section="section-1",
        targets=["弱收敛"],
    )
    second = deepcopy(first)
    second.update({"ordinal": 2, "evidence_block_ids": ["outside"], "user_message": first["user_message"]})
    errors = validate_authored_cases(
        [first, second],
        expected_styles={"keyword_topic": 2},
        valid_object_ids={"object-1"},
        valid_block_ids={"block-1"},
    )
    assert any("duplicate or near-duplicate" in error for error in errors)
    assert any("evidence blocks are missing or invalid" in error for error in errors)


def test_dataset_distribution_requires_example_mix_chapters_and_section_cap() -> None:
    cases = [
        _case(
            index,
            "keyword_topic",
            f"教材中关于概念甲{index}的相关结论是什么？",
            primary=f"object-{index}",
            section="same-section" if index < 4 else f"section-{index}",
            targets=[f"概念甲{index}"],
        )
        for index in range(1, 5)
    ]
    errors = validate_dataset_distribution(
        cases,
        object_types={f"object-{index}": "theorem" for index in range(1, 5)},
        object_chapters={f"object-{index}": "chapter-one" for index in range(1, 5)},
        min_chapters=2,
    )
    assert any("same section" in error for error in errors)
    assert any("chapter coverage" in error for error in errors)
    assert any("example count" in error for error in errors)
