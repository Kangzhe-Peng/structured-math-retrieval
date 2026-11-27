"""Evidence-backed 0/1-hop mathematical-object relations."""

from __future__ import annotations

import re

from structured_math_retrieval.db.repositories.textbook_v2 import (
    TextbookObjectRepository,
    TextbookRelationRepository,
)
from structured_math_retrieval.db.schema import TextbookObject
from structured_math_retrieval.models.document import DocumentBlock


class TextbookRelationService:
    def __init__(self, *, objects: TextbookObjectRepository, relations: TextbookRelationRepository) -> None:
        self._objects = objects
        self._relations = relations

    async def rebuild(self, *, book_id: str, blocks: list[DocumentBlock]) -> int:
        objects = await self._objects.list_for_book(book_id)
        block_by_id = {block.id: block for block in blocks}
        specs = _build_relations(objects, block_by_id)
        return await self._relations.replace_for_book(book_id, specs)


def _build_relations(objects: list[TextbookObject], block_by_id: dict[str, DocumentBlock]) -> list[dict[str, object]]:
    specs: list[dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()

    proof_by_block = {
        block_id: obj for obj in objects if obj.object_type == "proof" for block_id in obj.source_block_ids
    }
    for statement in objects:
        for proof_block_id in statement.proof_block_ids:
            proof = proof_by_block.get(proof_block_id)
            if proof is not None:
                _append(
                    specs,
                    seen,
                    source=proof,
                    target=statement,
                    relation_type="proves",
                    evidence=[proof_block_id],
                    confidence=1.0,
                )

    labelled = [obj for obj in objects if obj.canonical_label]
    for source in objects:
        text = "\n".join(
            block_by_id[block_id].text for block_id in source.source_block_ids if block_id in block_by_id
        ).lower()
        for target in labelled:
            if source.id == target.id or not target.canonical_label:
                continue
            if not _contains_label_reference(text, target.canonical_label):
                continue
            relation_type = "illustrates" if source.object_type == "example" else "uses"
            evidence = [block_id for block_id in source.source_block_ids if block_id in block_by_id]
            _append(
                specs,
                seen,
                source=source,
                target=target,
                relation_type=relation_type,
                evidence=evidence,
                confidence=0.95,
            )
            _append(
                specs,
                seen,
                source=target,
                target=source,
                relation_type="prerequisite_of",
                evidence=evidence,
                confidence=0.9,
            )
    return specs


def _contains_label_reference(text: str, label: str) -> bool:
    """Match a complete explicit label, never a numeric-label prefix.

    For example, ``Theorem 1.1`` must not match ``Theorem 1.10``.  The
    surrounding boundaries also keep prose identifiers such as ``A1.1b``
    from becoming evidence-backed relations.
    """
    pattern = rf"(?<![\w.]){re.escape(label.lower())}(?![\w.-])"
    return re.search(pattern, text.lower()) is not None


def _append(
    specs: list[dict[str, object]],
    seen: set[tuple[str, str, str]],
    *,
    source: TextbookObject,
    target: TextbookObject,
    relation_type: str,
    evidence: list[str],
    confidence: float,
) -> None:
    key = (source.id, target.id, relation_type)
    if key in seen:
        return
    seen.add(key)
    specs.append(
        {
            "source_object_id": source.id,
            "target_object_id": target.id,
            "relation_type": relation_type,
            "evidence_block_ids": list(dict.fromkeys(evidence)),
            "generation_method": "deterministic_explicit_reference",
            "confidence": confidence,
            "review_status": "approved",
            "schema_version": "v2.0.1",
        }
    )
