"""Fail-closed providers. A cache miss is never turned into invented vectors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from structured_math_retrieval.providers.base import GenerateRequest, GenerateResult, ProviderKind


class OfflineNetworkError(RuntimeError):
    pass


class OfflineEmbedding:
    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, texts: Sequence[str]) -> Any:
        self.calls += 1
        raise OfflineNetworkError("Query vector is not cached. Enable online mode explicitly or prewarm first.")


class OfflineProvider:
    kind = ProviderKind.FAKE
    model_name = "offline-prohibited"

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        raise OfflineNetworkError("Generation is prohibited in offline mode")
