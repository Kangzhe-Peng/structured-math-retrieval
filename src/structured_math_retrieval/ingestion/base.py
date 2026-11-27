"""解析适配器协议（规格 2.2）。

MinerU 必须可替换：核心应用不依赖 MinerU 在同一环境运行。
当前实现：
- :class:`PdfTextAdapter`：内置 PyMuPDF 机械解析（无 MinerU 时可用）；
- :class:`MinerUAdapter`：调用本地 MinerU CLI / 导入已生成目录。
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from structured_math_retrieval.models.document import DocumentBlock


class ParsedDocument(BaseModel):
    """一次解析的规范化结果。"""

    book_id: str
    page_count: int | None = None
    blocks: list[DocumentBlock] = []
    warnings: list[str] = []
    parser_name: str = "unknown"
    parser_version: str = "unknown"
    parser_config: dict[str, object] = {}
    artifact_hash: str | None = None
    source_dir: str | None = None


class ParserAdapter(Protocol):
    """解析器接口：上传 PDF 或直接导入已解析目录。"""

    async def parse_pdf(self, pdf_path: Path, *, work_dir: Path) -> ParsedDocument: ...


class ParsedDirectoryAdapter(Protocol):
    async def parse_directory(self, parsed_dir: Path, *, book_id: str) -> ParsedDocument: ...
