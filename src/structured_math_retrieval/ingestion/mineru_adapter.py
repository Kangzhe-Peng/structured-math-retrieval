"""MinerU 3.x adapter with content-list-v2 as the canonical input."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from structured_math_retrieval.ingestion.base import ParsedDocument
from structured_math_retrieval.ingestion.errors import ParserUnavailableError
from structured_math_retrieval.ingestion.normalize import _detect_block_type, normalize_markdown
from structured_math_retrieval.models.document import BlockType, DocumentBlock

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_OBJECT_BOUNDARY = re.compile(
    r"(?=(?<!cf\.)(?<!e\.g\.)(?:^|(?<=[.!?。！？]))\s*(?:Definition|Theorem|Lemma|Proposition|Corollary|Example|Exercise|Proof|Remark|"
    r"定义|定理|引理|命题|推论|例|例题|习题|证明|注)\s*[0-9０-９]+(?:[.．][0-9０-９]+)*)",
    re.IGNORECASE | re.MULTILINE,
)


class MinerUAdapter:
    """Run MinerU in an isolated interpreter and normalize its JSON artifacts."""

    def __init__(
        self,
        *,
        python: Path | str = Path("data/mineru/venv/Scripts/python.exe"),
        backend: str = "pipeline",
        method: str = "auto",
        language: str = "en",
        formula: bool = True,
        table: bool = True,
        model_source: str = "modelscope",
        model_dir: Path | str = Path("data/mineru/models"),
    ) -> None:
        self._python = Path(python)
        self._backend = backend
        self._method = method
        self._language = language
        self._formula = formula
        self._table = table
        self._model_source = model_source
        self._model_dir = Path(model_dir)

    @property
    def config(self) -> dict[str, object]:
        return {
            "backend": self._backend,
            "method": self._method,
            "language": self._language,
            "formula": self._formula,
            "table": self._table,
            "model_source": self._model_source,
            "model_dir": str(self._model_dir.resolve()),
        }

    def is_available(self) -> bool:
        return self._python.is_file()

    async def parse_pdf(self, pdf_path: Path, *, work_dir: Path) -> ParsedDocument:
        if not self.is_available():
            raise ParserUnavailableError(f"MinerU 独立解释器不存在: {self._python}")
        work_dir.mkdir(parents=True, exist_ok=True)
        command = [
            str(self._python),
            "-c",
            "from mineru.cli.client import main; main()",
            "-p",
            str(pdf_path.resolve()),
            "-o",
            str(work_dir.resolve()),
            "-b",
            self._backend,
            "-m",
            self._method,
            "-l",
            self._language,
            "-f",
            str(self._formula).lower(),
            "-t",
            str(self._table).lower(),
        ]
        env = os.environ.copy()
        env.update(
            {
                "MINERU_MODEL_SOURCE": self._model_source,
                "MODELSCOPE_CACHE": str((self._model_dir / "modelscope").resolve()),
                "HF_HOME": str((self._model_dir / "huggingface").resolve()),
                "MINERU_DEVICE_MODE": "cpu",
                "MINERU_PROCESSING_WINDOW_SIZE": "1",
            }
        )
        try:
            proc = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
            )
            output, _ = await proc.communicate()
        except OSError as exc:
            raise ParserUnavailableError(f"MinerU 启动失败: {exc}") from exc
        if proc.returncode != 0:
            tail = output.decode("utf-8", errors="replace")[-4000:]
            raise ParserUnavailableError(f"MinerU 解析失败（exit={proc.returncode}）: {tail}")
        return await self.parse_directory(work_dir, book_id=pdf_path.stem)

    async def parse_directory(self, parsed_dir: Path, *, book_id: str) -> ParsedDocument:
        if not parsed_dir.is_dir():
            raise ParserUnavailableError(f"解析目录不存在: {parsed_dir}")
        v2_path = _find_artifact(parsed_dir, "*_content_list_v2.json", "content_list_v2.json")
        legacy_path = _find_artifact(parsed_dir, "*_content_list.json", "content_list.json")
        warnings: list[str] = []
        if v2_path is not None:
            data = _load_json(v2_path)
            blocks = _blocks_from_v2(data, book_id)
            page_count = len(data) if isinstance(data, list) else None
            artifact = v2_path
        elif legacy_path is not None:
            data = _load_json(legacy_path)
            blocks = _blocks_from_legacy(data, book_id)
            page_count = _legacy_page_count(data)
            artifact = legacy_path
            warnings.append("MinerU content_list_v2 不存在，已使用 legacy content_list")
        else:
            markdown = _find_artifact(parsed_dir, "*.md")
            if markdown is None:
                raise ParserUnavailableError("MinerU 输出缺少 content_list_v2、content_list 和 Markdown")
            blocks = normalize_markdown(markdown.read_text(encoding="utf-8"), book_id=book_id)
            page_count = None
            artifact = markdown
            warnings.append("结构化 content list 不存在，已使用诊断 Markdown")
        if not blocks:
            raise ParserUnavailableError("MinerU 输出没有产生可用文本块")
        bad = sum(bool(_CONTROL.search(block.text) or "�" in block.text) for block in blocks)
        if bad:
            raise ParserUnavailableError(f"MinerU 输出仍包含非法控制字符或替换符：{bad} 个块")
        return ParsedDocument(
            book_id=book_id,
            page_count=page_count,
            blocks=blocks,
            warnings=warnings,
            parser_name="mineru",
            parser_version=_mineru_version(),
            parser_config=self.config,
            artifact_hash=_sha256(artifact),
            source_dir=str(artifact.parent.resolve()),
        )


def _find_artifact(root: Path, *patterns: str) -> Path | None:
    for pattern in patterns:
        matches = sorted(root.rglob(pattern))
        if matches:
            return matches[0]
    return None


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ParserUnavailableError(f"MinerU JSON 无法读取: {path}: {exc}") from exc


def _blocks_from_v2(data: Any, book_id: str) -> list[DocumentBlock]:
    if isinstance(data, dict):
        data = data.get("content_list_v2") or data.get("pages") or []
    if not isinstance(data, list):
        raise ParserUnavailableError("content_list_v2 顶层必须是按页组织的数组")
    blocks: list[DocumentBlock] = []
    headings: list[str] = []
    for page_idx, page in enumerate(data):
        entries = page.get("contents", []) if isinstance(page, dict) else page
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            for text, forced_type, level in _v2_entry_texts(entry):
                for piece in _split_object_boundaries(text):
                    block_type, label = _detect_block_type(piece)
                    if forced_type is not None and block_type is BlockType.PARAGRAPH:
                        block_type = forced_type
                    if block_type is BlockType.HEADING:
                        heading_level = max(1, min(level or 1, 6))
                        headings[:] = headings[: heading_level - 1]
                        headings.append(piece.strip())
                    blocks.append(
                        DocumentBlock(
                            id=f"p{page_idx + 1}-b{len(blocks)}",
                            book_id=book_id,
                            page_start=page_idx + 1,
                            page_end=page_idx + 1,
                            order_index=len(blocks),
                            block_type=block_type,
                            label=label,
                            heading_path=list(headings if block_type is not BlockType.HEADING else headings[:-1]),
                            text=piece.strip(),
                            raw_text=piece.strip() if label else None,
                            bbox=_bbox(entry.get("bbox")),
                            source_json={"mineru_schema": "content_list_v2", "entry": entry},
                        )
                    )
    return blocks


def _v2_entry_texts(entry: dict[str, Any]) -> list[tuple[str, BlockType | None, int | None]]:
    kind = str(entry.get("type") or "")
    raw_content = entry.get("content")
    content: dict[str, Any] = raw_content if isinstance(raw_content, dict) else {}
    if kind == "title":
        return [(_render_spans(content.get("title_content")), BlockType.HEADING, _int(content.get("level")))]
    if kind == "paragraph":
        return [(_render_spans(content.get("paragraph_content")), None, None)]
    if kind == "equation_interline":
        math = str(content.get("math_content") or "").strip()
        return [(f"\\[{math}\\]", BlockType.FORMULA, None)] if math else []
    if kind in {"list", "index"}:
        result: list[tuple[str, BlockType | None, int | None]] = []
        for item in content.get("list_items", []):
            if isinstance(item, dict):
                result.append((_render_spans(item.get("item_content")), None, None))
        return result
    if kind in {"algorithm", "code"}:
        # MinerU occasionally uses these layout classes for boxed mathematical
        # statements/examples (not executable code). Preserve their semantic text
        # and let the normal label parser determine the object type.
        spans = content.get("algorithm_content") or content.get("code_content") or content.get("content")
        text = _render_spans(spans)
        return [(text, None, None)] if text else []
    if kind in {"image", "chart"}:
        caption = _render_spans(content.get("image_caption") or content.get("chart_caption"))
        source = content.get("image_source") or {}
        path = source.get("path") if isinstance(source, dict) else ""
        text = caption or str(content.get("content") or path or "")
        return [(text, BlockType.FIGURE, None)] if text else []
    if kind == "table":
        caption = _render_spans(content.get("table_caption"))
        html = str(content.get("html") or "")
        text = "\n".join(value for value in (caption, html) if value)
        return [(text, BlockType.UNKNOWN, None)] if text else []
    return []


def _render_spans(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if not isinstance(value, list):
        return ""
    parts: list[str] = []
    for span in value:
        if isinstance(span, str):
            parts.append(span)
            continue
        if not isinstance(span, dict):
            continue
        content = str(span.get("content") or "")
        kind = str(span.get("type") or "")
        if "equation" in kind and content:
            parts.append(f"\\({content.strip()}\\)")
        else:
            parts.append(content)
    return "".join(parts).strip()


def _blocks_from_legacy(data: Any, book_id: str) -> list[DocumentBlock]:
    if isinstance(data, dict):
        data = data.get("content_list") or data.get("blocks") or []
    if not isinstance(data, list):
        raise ParserUnavailableError("legacy content_list 顶层必须是数组")
    markdown_parts: list[str] = []
    pages: list[int] = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        kind = str(entry.get("type") or "")
        text = str(entry.get("text") or entry.get("content") or "").strip()
        if kind == "equation" and text:
            text = f"\\[{text}\\]"
        if kind == "text" and entry.get("text_level") is not None:
            text = f"{'#' * max(1, min(_int(entry.get('text_level')) or 1, 6))} {text}"
        elif re.match(r"^(?:Chapter|Appendix|Part)\s+[0-9A-Za-z]+\b", text, re.IGNORECASE):
            text = f"# {text}"
        elif re.match(r"^\d+(?:\.\d+){1,2}\s+\S", text) or text.lower() == "exercises":
            text = f"## {text}"
        if text:
            markdown_parts.append(text)
            pages.append((_int(entry.get("page_idx")) or 0) + 1)
    blocks = normalize_markdown("\n\n".join(markdown_parts), book_id=book_id)
    if pages:
        for idx, block in enumerate(blocks):
            page = pages[min(idx, len(pages) - 1)]
            block.page_start = page
            block.page_end = page
            block.id = f"p{page}-b{idx}"
    return blocks


def _split_object_boundaries(text: str) -> list[str]:
    clean = _CONTROL.sub("", text).replace("�", "").strip()
    if not clean:
        return []
    if re.match(r"^(?:Proof|证明)\b", clean, re.IGNORECASE):
        return [clean]
    clean = re.sub(
        r"(?:即为|即)(?=(?:命题|定理|引理|推论|定义|例|习题)\s*[0-9])",
        "\n",
        clean,
    )
    starts = [match.start() for match in _OBJECT_BOUNDARY.finditer(clean)]
    if not starts or (len(starts) == 1 and starts[0] == 0):
        return [clean]
    points = sorted({0, *starts})
    ends = [*points[1:], len(clean)]
    return [clean[start:end].strip() for start, end in zip(points, ends, strict=True) if clean[start:end].strip()]


def _legacy_page_count(data: Any) -> int | None:
    if not isinstance(data, list):
        return None
    pages = [_int(value.get("page_idx")) for value in data if isinstance(value, dict)]
    valid = [value for value in pages if value is not None]
    return max(valid) + 1 if valid else None


def _bbox(value: Any) -> list[float] | None:
    if isinstance(value, list) and len(value) == 4 and all(isinstance(item, (int, float)) for item in value):
        return [float(item) for item in value]
    return None


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mineru_version() -> str:
    try:
        return version("mineru")
    except PackageNotFoundError:
        return "3.2.1"
