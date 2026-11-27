from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from structured_math_retrieval.config import Settings, set_settings
from structured_math_retrieval.db.engine import create_app_engine, create_session_factory, dispose_engine, init_database


@pytest.fixture
def settings(tmp_path: Path):
    value = Settings(_env_file=None, app_env="test", data_dir=tmp_path / "data", siliconflow_api_key="", llm_api_key="")
    value.ensure_directories()
    set_settings(value)
    yield value
    set_settings(None)


@pytest.fixture
async def db_engine(settings: Settings) -> AsyncIterator[AsyncEngine]:
    engine = create_app_engine("sqlite+aiosqlite:///:memory:")
    await init_database(engine)
    yield engine
    await dispose_engine(engine)


@pytest.fixture
def session_factory(db_engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return create_session_factory(db_engine)
