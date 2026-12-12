"""
AgentDeps and build_deps — agent dependency bundle and lifecycle management.

Separated from types.py because this module contains active infrastructure
(session lifecycle, lock management, factory guard) rather than passive domain types.
"""
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from types import TracebackType
from typing import AsyncIterator, Self

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from agent.types import AgentAppState, AgentConfig, AgentLockedError, AgentNotFoundError
from agent.crud import get_agent_record
from db.connection import ReadOnlyEngine, ReadOnlySession, get_session
from db.models import AgentRecord

LOCK_TIMEOUT_SECONDS: int = 60
WRITE_LOCK_TIMEOUT_SECONDS: int = 60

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


class WriteTransaction:
    """Yielded by write_scope: the session for other rows, and the agent's row for this scope.

    Code that owns a session for a row that is not committed yet (agent creation,
    api/routes.py) may also construct it directly, wrapping its own session.

    It closes itself when its `async with` block exits, normally or not; afterwards
    `.agent_record` raises, so the session-bound ORM object cannot escape its transaction.
    """

    def __init__(self, session: AsyncSession, record: AgentRecord) -> None:
        self.session = session
        self._record = record
        self._closed = False

    @property
    def agent_record(self) -> AgentRecord:
        """The agent's row for THIS scope — the only sanctioned way to write agent fields."""
        if self._closed:
            raise RuntimeError("WriteTransaction is closed: the write scope has exited")
        return self._record

    def close(self) -> None:
        self._closed = True

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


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

    Construction is guarded: callers must pass the private _deps_token — the token
    build_deps passes. Tests construct directly with the same token.
    """

    def __init__(
        self,
        rw_engine: AsyncEngine,
        ro_engine: ReadOnlyEngine,
        agent_record: AgentRecord,
        *,
        _token: object | None = None,
    ) -> None:
        if _token is not _deps_token:
            raise RuntimeError(
                "AgentDeps must be constructed via build_deps, or directly with its "
                "_deps_token (TESTS ONLY!)."
            )
        self._rw_engine = rw_engine
        self._ro_engine = ro_engine
        # Snapshot eagerly so agent_record is plain data from here on — readable in sync
        # code, by any task, and never lazily touching a session or greenlet.
        self._agent_record = AgentRecordDTO.model_validate(agent_record)
        self._write_lock = asyncio.Lock()
        # Task that has a write lock held
        self._write_owner: asyncio.Task | None = None

    @asynccontextmanager
    async def write_scope(self) -> AsyncIterator[WriteTransaction]:
        """Open a write session: yields WriteTransaction for agent-field and other-row writes.

        Each scope loads a FRESH copy of the agent's row. On normal exit the scope commits,
        reads the stored row back and swaps in the committed-state snapshot; if the body or
        the commit raises, nothing is saved and the snapshot is left untouched (the session
        context manager rolls back). The transaction is closed and the lock released on every
        exit path, including cancellation.

        Why this scope takes the per-deps lock even though each scope gets its own row: two
        concurrent commits would each be correct in the DB, but the last snapshot swap would
        win and drop the other scope's change. The lock orders the commits and the snapshot
        swaps. It also prevents same field stomping.

        Deadlock rule: a write_scope body must only do DB work. Never await another task or
        slow I/O while holding it. Violating can cause another task which is awaiting a write lock
        to time out.

        Pysqlite caveat: with SQLite's legacy transaction control, BEGIN is emitted before the
        first INSERT/UPDATE/DELETE, so reads inside a scope that precede the first write run
        OUTSIDE the DB transaction. Fine given the agent lock plus this write lock, but
        write_scope does not provide DB-level read-modify-write isolation.

        Usage:
            async with deps.write_scope() as txn:
                txn.agent_record.context_window_start = new_value
                await txn.session.execute(...)  # other DB work, committed with the scope
        """
        if self._write_owner is asyncio.current_task():
            raise RuntimeError(
                "nested write_scope in the same task — a scope body must not open another scope"
            )
        async with (
            self._write_lock_held(),
            AsyncSession(self._rw_engine) as session,
        ):
            record = await session.get(AgentRecord, self._agent_record.id)
            if record is None:
                raise AgentNotFoundError(f"Agent {self._agent_record.id!r} not found."
                                         "This should not be possible in this context.")
            async with WriteTransaction(session, record) as txn:
                yield txn
                await session.commit()
                # Swap in the stored row, read back so the snapshot cannot drift from the database.
                await session.refresh(record)
                self._agent_record = AgentRecordDTO.model_validate(record)

    @asynccontextmanager
    async def read_scope(self) -> AsyncIterator[ReadOnlySession]:
        """Yield a read-only session for DB reads (blocks, messages, etc.).

        Not needed for committed-state reads — deps.agent_record is always available.
        """
        async with get_session(self._ro_engine) as session:
            yield session

    @property
    def agent_record(self) -> AgentRecordDTO:
        """Last committed state of the agent's row.

        Raises for current task if it currently holds a write scope (it must read txn.agent_record
        to see in-flight state); every other caller gets the committed snapshot without
        needing a lock or session. asyncio.current_task() is only consulted while a scope
        is open, so plain synchronous code can always read this property.
        """
        if self._write_owner is not None and self._write_owner is asyncio.current_task():
            raise RuntimeError(
                "Cannot read deps.agent_record inside the owning task's write scope. "
                "Read txn.agent_record within the scope instead."
            )
        return self._agent_record

    @asynccontextmanager
    async def _write_lock_held(self) -> AsyncIterator[None]:
        """Hold the per-deps write lock, with the current task recorded as its owner, until the
        block exits."""
        # The timeout bounds only the acquire: a TimeoutError raised inside the block is not a
        # lock timeout.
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
        try:
            yield
        finally:
            self._write_owner = None
            self._write_lock.release()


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
