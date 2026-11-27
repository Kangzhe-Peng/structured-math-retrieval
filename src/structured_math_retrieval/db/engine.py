"""Async retrieval-only SQLite engine, schema versioning and session scopes."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from structured_math_retrieval.config import Settings, get_settings
from structured_math_retrieval.db.schema import Base


def app_db_url(settings: Settings) -> str:

    return f"sqlite+aiosqlite:///{settings.app_db_path}"


def create_app_engine(
    db_url: str | None = None,
    *,
    settings: Settings | None = None,
    echo: bool = False,
) -> AsyncEngine:
    """创建应用数据库异步引擎。



    传 db_url（例如 ``sqlite+aiosqlite:///:memory:``）时优先使用，

    否则使用配置中的 app.db 路径。

    """

    url = db_url if db_url is not None else app_db_url(settings or get_settings())

    kwargs: dict[str, object] = {"echo": echo}

    if url == "sqlite+aiosqlite:///:memory:":
        kwargs["poolclass"] = StaticPool

        kwargs["connect_args"] = {"check_same_thread": False}

    return create_async_engine(url, **kwargs)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:

    return async_sessionmaker(engine, expire_on_commit=False)


async def init_database(engine: AsyncEngine) -> None:
    """按 ORM 元数据建表 + FTS5 虚拟表（开发/测试用；正式环境使用 Alembic 迁移）。"""

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        version = (await conn.execute(text("PRAGMA user_version"))).scalar_one()
        if version not in (0, 1):
            raise ValueError("Unsupported retrieval schema version")
        if version == 0:
            await conn.execute(text("PRAGMA user_version=1"))

        await conn.execute(
            text(
                "CREATE VIRTUAL TABLE IF NOT EXISTS document_blocks_fts USING fts5("
                "book_id UNINDEXED, block_id UNINDEXED, text)"
            )
        )


async def drop_database(engine: AsyncEngine) -> None:
    """删除全部表（仅测试用）。"""

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


async def dispose_engine(engine: AsyncEngine) -> None:

    await engine.dispose()


@asynccontextmanager
async def session_scope(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """事务作用域：成功提交，异常回滚。"""

    async with session_factory() as session:
        try:
            yield session

            await session.commit()

        except BaseException:
            await session.rollback()

            raise
