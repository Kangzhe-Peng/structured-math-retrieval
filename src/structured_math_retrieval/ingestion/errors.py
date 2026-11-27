"""教材导入错误。"""

from __future__ import annotations

from structured_math_retrieval.exceptions import MathTutorError


class IngestionError(MathTutorError):
    """教材导入失败。"""


class ParserUnavailableError(IngestionError):
    """解析器（如 MinerU）当前不可用。"""


class DuplicateBookError(IngestionError):
    """相同 SHA-256 的教材已存在。"""


class CorrectionError(IngestionError):
    """人工修正文件非法或无法应用。"""
