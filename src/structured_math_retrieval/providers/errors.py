"""Provider 层错误基类。"""

from __future__ import annotations

from structured_math_retrieval.exceptions import MathTutorError


class ProviderError(MathTutorError):
    """Provider 调用失败。"""


class ProviderUnavailableError(ProviderError):
    """Provider 当前不可用（登录失效、进程崩溃、限流等）。"""
