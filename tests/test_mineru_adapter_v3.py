from __future__ import annotations

import json
from pathlib import Path

import pytest

from structured_math_retrieval.ingestion.errors import ParserUnavailableError
from structured_math_retrieval.ingestion.mineru_adapter import MinerUAdapter, _split_object_boundaries
from structured_math_retrieval.ingestion.structure import _heading_level
from structured_math_retrieval.models.document import BlockType
from structured_math_retrieval.textbook_search.object_registry import _build_specs, _deduplicate_specs


@pytest.mark.asyncio
async def test_content_list_v2_preserves_latex_bbox_and_boundaries() -> None:
    fixture = Path(__file__).resolve().parent / "fixtures" / "mineru_output_v2"
    parsed = await MinerUAdapter().parse_directory(fixture, book_id="book")

    assert parsed.parser_name == "mineru"
    assert parsed.page_count == 1
    assert parsed.artifact_hash
    proposition = next(block for block in parsed.blocks if block.block_type is BlockType.PROPOSITION)
    assert "\\(" in proposition.text
    assert "bigcup" in proposition.text
    assert proposition.bbox == [10.0, 50.0, 500.0, 110.0]
    assert "Definition 0.2" not in proposition.text
    assert any(block.block_type is BlockType.FORMULA and "\\[" in block.text for block in parsed.blocks)
    assert any(block.block_type is BlockType.DEFINITION for block in parsed.blocks)
    assert any(block.block_type is BlockType.EXAMPLE for block in parsed.blocks)


@pytest.mark.asyncio
async def test_content_list_v2_rejects_control_characters(tmp_path: Path) -> None:
    payload = [
        [{"type": "paragraph", "content": {"paragraph_content": [{"type": "text", "content": "bad\u0001text"}]}}]
    ]
    (tmp_path / "bad_content_list_v2.json").write_text(json.dumps(payload), encoding="utf-8")
    parsed = await MinerUAdapter().parse_directory(tmp_path, book_id="book")
    assert parsed.blocks[0].text == "badtext"


@pytest.mark.asyncio
async def test_content_list_v2_requires_artifact(tmp_path: Path) -> None:
    with pytest.raises(ParserUnavailableError, match="缺少"):
        await MinerUAdapter().parse_directory(tmp_path, book_id="book")


@pytest.mark.asyncio
async def test_adjacent_display_formula_is_part_of_statement_evidence() -> None:
    fixture = Path(__file__).resolve().parent / "fixtures" / "mineru_output_v2"
    parsed = await MinerUAdapter().parse_directory(fixture, book_id="book")
    specs = _build_specs(parsed.blocks, [], parser_version="mineru-3.2.1")
    proposition = next(value for value in specs if value["object_type"] == "proposition")
    assert len(proposition["statement_block_ids"]) == 2
    assert proposition["statement_block_ids"] == proposition["source_block_ids"]


def test_formula_after_explanatory_paragraph_is_not_attached_to_statement() -> None:
    from structured_math_retrieval.models.document import DocumentBlock

    blocks = [
        DocumentBlock(
            id="s",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=0,
            block_type=BlockType.PROPOSITION,
            label="Proposition 0.1",
            text="Statement.",
        ),
        DocumentBlock(
            id="f1",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=1,
            block_type=BlockType.FORMULA,
            text="\\[A=B\\]",
        ),
        DocumentBlock(
            id="p",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=2,
            block_type=BlockType.PARAGRAPH,
            text="A different construction.",
        ),
        DocumentBlock(
            id="f2",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=3,
            block_type=BlockType.FORMULA,
            text="\\[X=Y\\]",
        ),
    ]

    spec = _build_specs(blocks, [], parser_version="mineru-3.2.1")[0]

    assert spec["source_block_ids"] == ["s", "f1"]


def test_numbered_statement_clauses_are_attached_but_commentary_is_not() -> None:
    from structured_math_retrieval.models.document import DocumentBlock

    blocks = [
        DocumentBlock(
            id="s",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=0,
            block_type=BlockType.PROPOSITION,
            label="Proposition 0.22",
            text="Proposition 0.22. Suppose A is a family. Then",
        ),
        DocumentBlock(
            id="i",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=1,
            block_type=BlockType.PARAGRAPH,
            text="(i) The first condition holds.",
        ),
        DocumentBlock(
            id="ii",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=2,
            block_type=BlockType.PARAGRAPH,
            text="(ii) The second condition holds.",
        ),
        DocumentBlock(
            id="comment",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=3,
            block_type=BlockType.PARAGRAPH,
            text="Combining this with the definition gives more.",
        ),
        DocumentBlock(
            id="next",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=4,
            block_type=BlockType.DEFINITION,
            label="Definition 0.23",
            text="Definition 0.23.",
        ),
    ]

    proposition = _build_specs(blocks, [], parser_version="mineru-3.2.1")[0]

    assert proposition["statement_block_ids"] == ["s", "i", "ii"]
    assert proposition["source_block_ids"] == ["s", "i", "ii"]


def test_multipart_example_keeps_body_until_new_topic() -> None:
    from structured_math_retrieval.models.document import DocumentBlock

    blocks = [
        DocumentBlock(
            id="e",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=0,
            block_type=BlockType.EXAMPLE,
            label="Example 0.14",
            text="Example 0.14. i) Distance",
        ),
        DocumentBlock(
            id="f1",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=1,
            block_type=BlockType.FORMULA,
            text="\\[d_2(x,y)=|x-y|\\]",
        ),
        DocumentBlock(
            id="p1",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=2,
            block_type=BlockType.PARAGRAPH,
            text="This is a metric.",
        ),
        DocumentBlock(
            id="ii",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=3,
            block_type=BlockType.PARAGRAPH,
            text="ii) A function-space metric.",
        ),
        DocumentBlock(
            id="f2",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=4,
            block_type=BlockType.FORMULA,
            text="\\[d_\\infty(f,g)=\\sup|f-g|\\]",
        ),
        DocumentBlock(
            id="iii",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=5,
            block_type=BlockType.PARAGRAPH,
            text="iii) A restricted metric.",
        ),
        DocumentBlock(
            id="tail",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=6,
            block_type=BlockType.PARAGRAPH,
            text="Other equivalent metrics are available.",
        ),
        DocumentBlock(
            id="new",
            book_id="b",
            page_start=1,
            page_end=1,
            order_index=7,
            block_type=BlockType.PARAGRAPH,
            text="Let (X,d) be a metric space and define a ball.",
        ),
    ]

    example = _build_specs(blocks, [], parser_version="mineru-3.2.1")[0]

    assert example["body_block_ids"] == ["e", "f1", "p1", "ii", "f2", "iii", "tail"]
    assert example["source_block_ids"] == example["body_block_ids"]
    assert example["page_end"] == 1


def test_statement_formula_does_not_absorb_following_bullet_topic() -> None:
    from structured_math_retrieval.models.document import DocumentBlock

    blocks = [
        DocumentBlock(
            id="s",
            book_id="b",
            page_start=9,
            page_end=9,
            order_index=0,
            block_type=BlockType.PROPOSITION,
            label="Proposition 0.1",
            text="De Morgan laws.",
        ),
        DocumentBlock(
            id="f",
            book_id="b",
            page_start=9,
            page_end=9,
            order_index=1,
            block_type=BlockType.FORMULA,
            text="\\[(A\\cup B)^c=A^c\\cap B^c\\]",
        ),
        DocumentBlock(
            id="symmetric",
            book_id="b",
            page_start=9,
            page_end=9,
            order_index=2,
            block_type=BlockType.PARAGRAPH,
            text="• Symmetric difference: ...",
        ),
    ]

    proposition = _build_specs(blocks, [], parser_version="mineru-3.2.1")[0]

    assert proposition["source_block_ids"] == ["s", "f"]


def test_duplicate_object_specs_are_coalesced_by_persistent_identity() -> None:
    spec = {"alignment_key": "proof:theorem514", "content_hash": "abc"}
    other = {"alignment_key": "proof:theorem514", "content_hash": "def"}

    assert _deduplicate_specs([spec, dict(spec), other]) == [spec, other]


def test_object_boundary_does_not_split_inline_references() -> None:
    proof = "Proof of Proposition 11.34. We apply Lemma 11.29 to Proposition 11.34."
    paragraph = "This approach proves Theorem 1.4 and refers to Example 1.3."

    assert _split_object_boundaries(proof) == [proof]
    assert _split_object_boundaries(paragraph) == [paragraph]


def test_object_boundary_can_split_newline_started_objects() -> None:
    text = "Proposition 1. First statement.\nDefinition 2. Second object."

    assert _split_object_boundaries(text) == [
        "Proposition 1. First statement.",
        "Definition 2. Second object.",
    ]


def test_object_boundary_splits_sentence_started_object_but_not_reference() -> None:
    text = "Introductory sentence. Theorem 1.14. Main statement."
    reference = "This follows from Theorem 1.14 and remains useful."
    abbreviated_reference = "The image (cf. Example 11.10) is freely generated."

    assert _split_object_boundaries(text) == [
        "Introductory sentence.",
        "Theorem 1.14. Main statement.",
    ]
    assert _split_object_boundaries(reference) == [reference]
    assert _split_object_boundaries(abbreviated_reference) == [abbreviated_reference]


def test_object_boundary_splits_chinese_conclusive_object() -> None:
    text = "由此可得唯一性，即命题 1.17. Lebesgue 测度唯一."

    assert _split_object_boundaries(text) == [
        "由此可得唯一性，",
        "命题 1.17. Lebesgue 测度唯一.",
    ]


def test_proof_body_does_not_split_referenced_theorems() -> None:
    text = "Proof. Theorem 8.8.3 follows from Theorem 8.8.1 once we show this."

    assert _split_object_boundaries(text) == [text]


def test_mineru_chapter_heading_is_promoted_from_v2_level() -> None:
    from structured_math_retrieval.models.document import DocumentBlock

    block = DocumentBlock(
        id="chapter",
        book_id="book",
        page_start=1,
        page_end=1,
        order_index=0,
        block_type=BlockType.HEADING,
        text="第一 章",
        source_json={"entry": {"content": {"level": 2}}},
    )

    assert _heading_level(block) == 1


@pytest.mark.asyncio
async def test_algorithm_and_code_layouts_are_parsed_as_math_objects(tmp_path: Path) -> None:
    payload = [
        [
            {
                "type": "algorithm",
                "content": {"algorithm_content": [{"type": "text", "content": "命题 4.3. 性质"}]},
            },
            {
                "type": "code",
                "content": {"code_content": [{"type": "text", "content": "例 6.21. 三角函数系"}]},
            },
        ]
    ]
    (tmp_path / "math_content_list_v2.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    parsed = await MinerUAdapter().parse_directory(tmp_path, book_id="book")

    assert [block.block_type for block in parsed.blocks] == [
        BlockType.PROPOSITION,
        BlockType.EXAMPLE,
    ]
