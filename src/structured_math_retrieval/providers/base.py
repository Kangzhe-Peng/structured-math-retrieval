"""Provider 抽象（v1.1）。

业务代码只依赖 :class:`Provider` 协议；真实实现为
:class:`~structured_math_retrieval.providers.deepseek.provider.DeepSeekProvider` 与
:class:`~structured_math_retrieval.providers.codex_subscription.provider.CodexSubscriptionProvider`。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel


class ProviderKind(StrEnum):
    DEEPSEEK = "deepseek"
    CODEX = "codex"
    FAKE = "fake"


@dataclass(frozen=True)
class GenerateRequest:
    """一次 Provider 调用请求。"""

    system_prompt: str = ""
    user_prompt: str = ""
    output_model: type[BaseModel] | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    thread_id: str | None = None
    purpose: str = ""
    effort: str | None = None
    context_dir: Path | None = None


@dataclass(frozen=True)
class GenerateResult:
    """Provider 调用结果。"""

    content: str
    model: str
    parsed: BaseModel | None = None
    usage: Mapping[str, int] = field(default_factory=dict)
    reasoning_content: str | None = None


@runtime_checkable
class Provider(Protocol):
    kind: ProviderKind
    model_name: str

    async def generate(self, request: GenerateRequest) -> GenerateResult: ...
