import logging
import sqlite3
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, NewType

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool
from starlette.requests import Request

from db.models import Base

logger = logging.getLogger(__name__)

ReadOnlyEngine = NewType("ReadOnlyEngine", AsyncEngine)
"""Nominal type for an engine whose connections are read-only. Created only by
create_readonly_sqlite_engine(); lets static analysis catch rw/ro wiring mistakes."""

ReadOnlySession = NewType("ReadOnlySession", AsyncSession)
"""Type alias for sessions bound to a read-only engine. Type-level only — communicates
intent in function signatures and lets type checkers catch passing a rw session where
read-only is expected. Yielded by AgentDeps.read_scope() and get_session()."""

_DB_BUSY_TIMEOUT_MS = 5000

# The oldest SQLite Agent Home runs on. 3.43 added octet_length, which the context-status
# query reads prompt sizes with; without it that query fails with "no such function".
SQLITE_MIN_VERSION = (3, 43, 0)


def check_sqlite_version() -> None:
    """Raise, naming the requirement and the remedy, if SQLite is older than required.

    Called once at server startup. Which SQLite this is, is a property of the Python build
    rather than of any package: the stdlib sqlite3 module (aiosqlite sits on top of it)
    links whatever library the interpreter was compiled against. Distro Pythons and the
    python:*-bookworm images link one older than this; uv-managed Pythons and
    python:*-trixie images bundle a newer one.
    """
    if sqlite3.sqlite_version_info >= SQLITE_MIN_VERSION:
        return
    required = ".".join(str(part) for part in SQLITE_MIN_VERSION)
    msg = (
        f"Agent Home needs SQLite {required} or newer; this Python is built against "
        f"{sqlite3.sqlite_version}. That is a property of the Python build, not a package: "
        f"install a Python linked against a newer SQLite (uv-managed Pythons bundle one)."
    )
    logger.critical(msg)
    raise RuntimeError(msg)


def _configure_sqlite_conn(dbapi_conn, _) -> None:
    """SQLAlchemy 'connect' event handler that applies standard SQLite PRAGMAs.

    Attach to any SQLite engine via:
        event.listens_for(engine.sync_engine, "connect")(_configure_sqlite_conn)
    """
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute(f"PRAGMA busy_timeout={_DB_BUSY_TIMEOUT_MS}")
    # WAL is persistent in the DB file header. On a mode=ro connection this PRAGMA is a no-op if
    # the file is already WAL, but raises "attempt to write a readonly database" if it isn't. Fine
    # in practice: the app's lifespan runs init_db on the rw engine (first connection, sets WAL)
    # before anything touches the ro engine, and the utils runners read the existing (WAL) prod DB.
    # A ro engine pointed at a never-WAL'd file (e.g. a foreign SQLite file) will fail here.
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.close()


def _create_sqlite_engine_from_url(url: str) -> AsyncEngine:
    engine = create_async_engine(url=url, poolclass=NullPool)
    event.listens_for(engine.sync_engine, "connect")(_configure_sqlite_conn)
    return engine


def create_sqlite_engine(db_path: str | Path) -> AsyncEngine:
    return _create_sqlite_engine_from_url(f"sqlite+aiosqlite:///{str(db_path)}")


def create_readonly_sqlite_engine(db_path: str | Path) -> ReadOnlyEngine:
    url = f"sqlite+aiosqlite:///file:{str(db_path)}?mode=ro&uri=true"
    return ReadOnlyEngine(_create_sqlite_engine_from_url(url))


async def init_db(engine: AsyncEngine) -> None:
    # TODO: Do we need to pass checkfirst or whatever = True or otherwise check if db already init? This is init_db's responsibility
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


@dataclass(frozen=True)
class Engines:
    """Typed container for rw/ro engine pair. Frozen to prevent accidental mutation.

    Runtime check in __post_init__ verifies ro engine is actually read-only.
    This catches wiring mistakes that static analysis can't (NewType is erased at runtime).
    """

    rw: AsyncEngine
    ro: ReadOnlyEngine

    def __post_init__(self) -> None:
        # ro engine URL should have mode=ro in query string
        # URL is like: sqlite+aiosqlite:///file:/path/to/db?mode=ro&uri=true
        url_str = str(self.ro.url)
        if "mode=ro" not in url_str:
            raise RuntimeError(
                f"Engines.ro is not a mode=ro engine. URL: {url_str}"
            )


def get_engines(request: Request) -> Engines:
    """Single typed accessor for engine pair. All engine access should go through this.

    Using a dedicated accessor (vs direct app.state access) ensures type checking works:
    app.state.__getattr__ returns Any, bypassing static analysis.
    """
    # Private access intentional here, this member intended to be accessed ONLY by this function
    return request.app.state._engines


@asynccontextmanager
async def get_session(engine: ReadOnlyEngine) -> AsyncIterator[ReadOnlySession]:
    """Yield a read-only session. No commit/rollback — callers must not write."""
    async with AsyncSession(engine) as session:
        yield ReadOnlySession(session)
