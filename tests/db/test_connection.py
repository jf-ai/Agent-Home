import sqlite3

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.pool import NullPool

from db.connection import (
    check_sqlite_version,
    create_readonly_sqlite_engine,
    create_sqlite_engine,
    get_session,
    init_db,
    Engines,
)
from db.models import AgentRecord, MessageRecord, MemoryBlockRecord

TABLE_NAMES = [AgentRecord.__tablename__, MessageRecord.__tablename__, MemoryBlockRecord.__tablename__]


@pytest_asyncio.fixture
async def raw_engine(tmp_path):
    """Engine created via create_sqlite_engine, no schema initialised. File-based SQLite
    so that multiple connections share the same database (unlike :memory:)."""
    db_path = str(tmp_path / "test.db")
    engine = create_sqlite_engine(db_path)
    assert str(engine.url) == f"sqlite+aiosqlite:///{db_path}"
    yield engine
    await engine.dispose()


# --- create_sqlite_engine ---

async def test_create_sqlite_engine_returns_async_engine(raw_engine):
    assert isinstance(raw_engine, AsyncEngine)


async def test_create_sqlite_engine_uses_null_pool(raw_engine):
    """NullPool is correct for async SQLite — avoids file-locking issues from connection reuse."""
    assert isinstance(raw_engine.pool, NullPool)


@pytest.mark.parametrize("make_engine", [create_sqlite_engine, create_readonly_sqlite_engine], ids=["rw", "ro"])
async def test_sqlite_engine_applies_pragmas(make_engine, tmp_path):
    """Both rw and ro engines apply WAL, foreign_keys, and busy_timeout on every connection."""
    db_path = str(tmp_path / "test.db")
    # Initialise the file so create_readonly_sqlite_engine can open it (harmless for rw)
    seed = create_sqlite_engine(db_path)
    async with seed.connect():
        pass
    await seed.dispose()
    engine = make_engine(db_path)
    try:
        async with engine.connect() as conn:
            assert (await conn.execute(text("PRAGMA journal_mode"))).scalar() == "wal"
            assert (await conn.execute(text("PRAGMA foreign_keys"))).scalar() == 1
            assert (await conn.execute(text("PRAGMA busy_timeout"))).scalar() == 5000
    finally:
        await engine.dispose()


@pytest.mark.parametrize(
    "make_engine, url_template",
    [
        pytest.param(create_sqlite_engine, "sqlite+aiosqlite:///{path}", id="rw"),
        pytest.param(
            create_readonly_sqlite_engine, "sqlite+aiosqlite:///file:{path}?mode=ro&uri=true", id="ro"
        ),
    ],
)
@pytest.mark.parametrize("as_path", [False, True], ids=["str", "path"])
async def test_engine_url_is_built_from_str_or_path(make_engine, url_template, as_path, tmp_path):
    """Both callers work: the path is str()ed into the URL rather than concatenated.

    A Path has no + operator, so a regression to string arithmetic fails here instead of
    at the next caller that happens to pass one.
    """
    db_path = tmp_path / "test.db"

    engine = make_engine(db_path if as_path else str(db_path))

    try:
        assert str(engine.url) == url_template.format(path=db_path)
    finally:
        await engine.dispose()


# --- create_readonly_sqlite_engine ---

class TestCreateReadonlySqliteEngine:
    """Read-only engines use SQLite mode=ro: reads succeed and writes are rejected."""

    @pytest_asyncio.fixture(autouse=True)
    async def setup(self, tmp_path):
        """Create and initialise a writable DB, then open a readonly engine against it."""
        db_path = str(tmp_path / "test.db")
        writable = create_sqlite_engine(db_path)
        await init_db(writable)
        await writable.dispose()

        self.engine = create_readonly_sqlite_engine(db_path)
        yield
        await self.engine.dispose()

    async def test_uses_readonly_sqlite_uri(self):
        assert self.engine.url.query["mode"] == "ro"
        assert self.engine.url.query["uri"] == "true"

    async def test_can_read(self):
        async with self.engine.connect() as conn:
            result = await conn.execute(text("SELECT 1"))
            assert result.scalar() == 1

    async def test_cannot_write(self):
        with pytest.raises(Exception, match="attempt to write a readonly database"):
            async with self.engine.begin() as conn:
                await conn.execute(text("CREATE TABLE _readonly_test (id INTEGER)"))


# --- init_db ---

async def test_init_db_creates_tables(raw_engine):
    """Tables don't exist before init_db is called; they do after."""
    async with raw_engine.connect() as conn:
        for table_name in TABLE_NAMES:
            with pytest.raises(Exception, match="no such table"):
                await conn.execute(text("SELECT 1 FROM " + table_name))

    await init_db(raw_engine)

    async with raw_engine.connect() as conn:
        for table_name in TABLE_NAMES:
            await conn.execute(text("SELECT 1 FROM " + table_name))  # no error = table exists


# --- get_session (read-only) ---

@pytest_asyncio.fixture
async def ro_engine(tmp_path):
    """Read-only engine with schema initialised. File-based SQLite with mode=ro."""
    db_path = str(tmp_path / "test.db")
    # Create and init with a rw engine first (readonly can't create schema)
    rw = create_sqlite_engine(db_path)
    await init_db(rw)
    await rw.dispose()
    engine = create_readonly_sqlite_engine(db_path)
    yield engine
    await engine.dispose()


async def test_get_session_yields_async_session(ro_engine):
    async with get_session(ro_engine) as session:
        assert isinstance(session, AsyncSession)


async def test_get_session_bound_to_provided_engine(ro_engine):
    """Sessions are bound to the engine they were created from, not a global engine."""
    async with get_session(ro_engine) as session:
        assert session.bind is ro_engine


async def test_get_session_closes_on_context_exit(ro_engine):
    async with get_session(ro_engine) as session:
        await session.execute(text("SELECT 1"))  # triggers autobegin
        assert session.in_transaction()
    assert not session.in_transaction()


# --- Engines dataclass ---

class TestEngines:
    """Engines dataclass validates ro engine has mode=ro at construction time."""

    async def test_constructs_with_correct_engines(self, raw_engine, ro_engine):
        """Engines constructs successfully when ro engine is actually read-only."""
        engines = Engines(rw=raw_engine, ro=ro_engine)
        assert engines.rw is raw_engine
        assert engines.ro is ro_engine

    async def test_rejects_swapped_engines(self, raw_engine, ro_engine):
        """Engines raises RuntimeError if ro slot gets a non-readonly engine."""
        with pytest.raises(RuntimeError, match="not a mode=ro engine"):
            Engines(rw=ro_engine, ro=raw_engine)


# --- check_sqlite_version ---

def test_check_sqlite_version_passes_on_a_compliant_build():
    """The suite itself needs a compliant SQLite; this also guards against the check ever
    raising unconditionally."""
    check_sqlite_version()


def test_check_sqlite_version_names_the_requirement_and_the_build(monkeypatch):
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 40, 1))
    monkeypatch.setattr(sqlite3, "sqlite_version", "3.40.1")

    with pytest.raises(RuntimeError, match=r"SQLite 3\.43\.0 or newer.*built against 3\.40\.1"):
        check_sqlite_version()
