"""
AgentDeps and build_deps — agent dependency bundle and lifecycle management.

Separated from types.py because this module contains active infrastructure
(session lifecycle, lock management, factory guard) rather than passive domain types.
"""
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncIterator

from pydantic import BaseModel, field_validator
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from agent.types import AgentAppState, AgentConfig, AgentLockedError, AgentNotFoundError
from agent.crud import get_agent_record
from db.connection import ReadOnlyEngine, ReadOnlySession, get_session
from db.models import AgentRecord

LOCK_TIMEOUT_SECONDS: int = 60
WRITE_LOCK_TIMEOUT_SECONDS: float = 60

_deps_token = object()
"""Module-level sentinel proving AgentDeps was constructed via build_deps.
Not importable by convention — only this module should use it."""


class AgentRecordDTO(BaseModel, frozen=True, extra="forbid", from_attributes=True):
    """Immutable committed-state snapshot of an AgentRecord row.

    AgentDeps hands this out for reads: it is plain data, never attached to a session,
    so it can be read from sync code and by any task without lock or greenlet concerns.
    """
    id: str
    name: str
    agent_config: AgentConfig
    system_instructions: str
    compiled_system_prompt: str
    sys_prompt_compiled_at: datetime | None
    context_window_start: int
    compaction_warning_fired: bool

    @field_validator("system_instructions", mode="before")
    @classmethod
    def _coalesce_none_instructions(cls, value: object) -> object:
        """Legacy rows may carry NULL in this column; readers must never see None."""
        return value if value is not None else ""


class WriteTransaction:
    """Yielded by write_scope: the session for other rows, and the agent's row for this scope.

    The scope closes the transaction on exit (normal or exceptional); afterwards `.record`
    raises, so the session-bound ORM object cannot escape its transaction.
    """

    def __init__(self, session: AsyncSession, record: AgentRecord) -> None:
        self.session = session
        self._record = record
        self._closed = False

    @property
    def record(self) -> AgentRecord:
        """The agent's row for THIS scope — the only sanctioned way to write agent fields."""
        if self._closed:
            raise RuntimeError("WriteTransaction is closed: the write scope has exited")
        return self._record

    def close(self) -> None:
        self._closed = True


class AgentDeps:
    """
    Dependency bundle for stateful agents. Instances built by build_deps hold the agent's
    AgentAppState.lock for their lifetime, so at most one such deps exists per agent at a time.
    This is an in-process lock, not a DB write lock: code holding its own session can still
    write the agent's rows. The only sanctioned way to get write access to the db though is
    through deps, so as long as nothing violates that, the in-process lock is effectively a
    write lock.

    State model: deps holds an immutable committed-state snapshot of the agent's row
    (AgentRecordDTO). All agent-field writes go through write_scope, which yields a
    WriteTransaction carrying a fresh session-bound copy of the row; on commit the snapshot
    is swapped for the new committed state. Committed reads need no lock or session
    (deps.agent_record), and reads during a scope only happen outside the owning task —
    so concurrent tool calls see only committed values and cannot corrupt each other.

    Why a per-deps lock at all, when each scope gets its own row: two concurrent commits
    would each be correct in the DB, but the last snapshot swap would win and drop the
    other scope's change. The lock orders the commits and the snapshot swaps.

    Deadlock rule: a write_scope body must only do DB work. Never await another task or
    slow I/O while holding it — the acquire timeout turns a violation into a loud error
    rather than a hang.

    Pysqlite caveat: with SQLite's legacy transaction control, BEGIN is emitted before the
    first INSERT/UPDATE/DELETE, so reads inside a scope that precede the first write run
    OUTSIDE the DB transaction. Fine given the agent lock plus this write lock, but
    write_scope does not provide DB-level read-modify-write isolation.

    Construction is guarded: callers must either pass the private _deps_token (from
    build_deps) or explicitly pass bypass_factory_guard=True (for bootstrap cases like
    the create_agent route, and tests).
    """

    def __init__(
        self,
        rw_engine: AsyncEngine,
        ro_engine: ReadOnlyEngine,
        agent_record: AgentRecord,
        *,
        _token: object | None = None,
        bypass_factory_guard: bool = False,
    ) -> None:
        if not bypass_factory_guard and _token is not _deps_token:
            raise RuntimeError(
                "AgentDeps must be constructed via build_deps. "
                "If you have a legitimate reason to construct directly "
                "(bootstrap, tests), pass bypass_factory_guard=True."
            )
        self._rw_engine = rw_engine
        self._ro_engine = ro_engine
        # Snapshot eagerly so agent_record is plain data from here on — readable in sync
        # code, by any task, and never lazily touching a session or greenlet.
        self._agent_record = AgentRecordDTO.model_validate(agent_record)
        self._write_lock = asyncio.Lock()
        self._write_owner: asyncio.Task | None = None

    @property
    def agent_record(self) -> AgentRecordDTO:
        """Last committed state of the agent's row.

        Raises for the task that currently holds a write scope (it must read txn.record
        to see in-flight state); every other caller gets the committed snapshot without
        needing a lock or session. asyncio.current_task() is only consulted while a scope
        is open, so plain synchronous code can always read this property.
        """
        if self._write_owner is not None and self._write_owner is asyncio.current_task():
            raise RuntimeError(
                "Cannot read deps.agent_record inside the owning task's write scope. "
                "Read txn.record within the scope instead."
            )
        return self._agent_record

    @asynccontextmanager
    async def write_scope(self) -> AsyncIterator[WriteTransaction]:
        """Open a write session: yields WriteTransaction for agent-field and other-row writes.

        Each scope loads a FRESH copy of the agent's row. On normal exit the scope commits
        and swaps the committed-state snapshot; on any exception nothing is saved and the
        snapshot is left untouched (the session context manager rolls back). The transaction
        is closed and the lock released on every exit path, including cancellation.

        Usage:
            async with deps.write_scope() as txn:
                txn.record.context_window_start = new_value
                await txn.session.execute(...)  # other DB work, committed with the scope
        """
        if self._write_owner is asyncio.current_task():
            raise RuntimeError(
                "nested write_scope in the same task — a scope body must not open another scope"
            )
        try:
            async with asyncio.timeout(WRITE_LOCK_TIMEOUT_SECONDS):
                await self._write_lock.acquire()
        except TimeoutError:
            # The lock was NOT acquired (cancellation during acquire leaves it free) — release nothing.
            raise RuntimeError(
                f"Agent {self._agent_record.id!r} write lock not acquired within "
                f"{WRITE_LOCK_TIMEOUT_SECONDS}s (timeout)"
            )
        self._write_owner = asyncio.current_task()
        txn: WriteTransaction | None = None
        try:
            async with AsyncSession(self._rw_engine, expire_on_commit=False) as session:
                record = await session.get(AgentRecord, self._agent_record.id)
                if record is None:
                    raise AgentNotFoundError(f"Agent {self._agent_record.id!r} not found")
                txn = WriteTransaction(session, record)
                yield txn
                await session.commit()
                # Swap only after commit, so the snapshot never shows uncommitted state.
                self._agent_record = AgentRecordDTO.model_validate(record)
        finally:
            if txn is not None:
                txn.close()
            self._write_owner = None
            self._write_lock.release()

    @asynccontextmanager
    async def read_scope(self) -> AsyncIterator[ReadOnlySession]:
        """Yield a read-only session for DB reads (blocks, messages, etc.).

        Not needed for committed-state reads — deps.agent_record is always available.
        """
        async with get_session(self._ro_engine) as session:
            yield session


@asynccontextmanager
async def build_deps(
    agent_id: str,
    agent_app_state: AgentAppState,
    rw_engine: AsyncEngine,
    ro_engine: ReadOnlyEngine,
    timeout: float = LOCK_TIMEOUT_SECONDS,
) -> AsyncIterator[AgentDeps]:
    """Async context manager that acquires the agent lock and yields AgentDeps.

    Lock-then-fetch: acquires lock BEFORE fetching from DB to prevent stale state.
    Releases lock on exit (normal or exception) via try/finally.
    """
    try:
        await asyncio.wait_for(agent_app_state.lock.acquire(), timeout=timeout)
    except asyncio.TimeoutError:
        raise AgentLockedError(f"Agent {agent_id!r} did not become available within {timeout}s")

    try:
        async with get_session(ro_engine) as session:
            agent_record = await get_agent_record(session, agent_id)
        if agent_record is None:
            raise AgentNotFoundError(f"Agent {agent_id!r} not found")

        deps = AgentDeps(rw_engine, ro_engine, agent_record, _token=_deps_token)
        yield deps
    finally:
        # Clear cancel_requested on exit to prevent a stale signal (e.g. a cancel that arrived
        # during teardown) from leaking into the next run. Tradeoff: if a second client is waiting
        # on the lock and sent a cancel for their queued run, that cancel is silently lost here.
        # Acceptable for now — our "queue" is just lock waiters with no ordering guarantees and no
        # run attribution. When we add a real queue, cancels should be associated with a specific
        # run so this ambiguity goes away.
        agent_app_state.cancel_requested.clear()
        agent_app_state.lock.release()
