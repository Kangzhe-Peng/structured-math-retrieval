"""Manually authored gold imports default to pending; never self-approve cases."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from structured_math_retrieval.runtime import RetrievalRuntime


class CaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    book_id: str
    user_message: str = Field(min_length=1)
    chapter_id: str | None = None
    focus_ref: str | None = None
    source_requirement: str = "textbook_required"
    expected_primary_object_ids: list[str] = Field(default_factory=list)
    acceptable_object_ids: list[str] = Field(default_factory=list)
    forbidden_object_ids: list[str] = Field(default_factory=list)
    expected_section_ids: list[str] = Field(default_factory=list)
    evidence_block_ids: list[str] = Field(default_factory=list)
    max_primary: int = Field(default=1, ge=0)
    expected_mode: str = "broad_discovery"
    expected_status: Literal["resolved", "unresolved", "ambiguous"] = "resolved"
    authoring_notes: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)


async def import_authored_dataset(runtime: RetrievalRuntime, payload: Any, *, name: str, split: str) -> dict[str, Any]:
    if await runtime.evaluations.get_dataset_by_name(name) is not None:
        raise FileExistsError("An existing dataset cannot be replaced by an authoring import")
    records = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not records:
        raise ValueError("Authored dataset requires a nonempty cases list")
    cases = [CaseInput.model_validate(value) for value in records]
    for case in cases:
        if await runtime.books.get_book(case.book_id) is None:
            raise ValueError("Unknown textbook in authored case")
        gold = set(case.expected_primary_object_ids) | set(case.acceptable_object_ids)
        if gold & set(case.forbidden_object_ids):
            raise ValueError("Gold and forbidden object roles cannot overlap")
        if case.expected_status == "resolved" and not case.expected_primary_object_ids:
            raise ValueError("Resolved gold must name an expected primary object")
        for object_id in gold | set(case.forbidden_object_ids):
            obj = await runtime.objects.get(object_id)
            if obj is None or obj.book_id != case.book_id or obj.status != "active":
                raise ValueError("Gold references must belong to active objects in the same textbook")
        for block_id in case.evidence_block_ids:
            block = await runtime.blocks.get(block_id)
            if block is None or block.book_id != case.book_id:
                raise ValueError("Evidence block does not belong to this textbook")
    from structured_math_retrieval.artifacts import fingerprint

    dataset = await runtime.evaluations.get_or_create_dataset(
        name=name,
        split=split,
        book_ids=sorted({case.book_id for case in cases}),
        prompt_hash="manual-authoring:" + fingerprint(records),
    )
    for ordinal, case in enumerate(cases, 1):
        await runtime.evaluations.append_case(
            dataset.id, {**case.model_dump(), "ordinal": ordinal, "review_status": "pending", "review_notes": ""}
        )
    return {"dataset_id": dataset.id, "cases": len(cases), "review_status": "pending", "independent_runs_created": 0}
