"""Tests for AgentDeps construction, build_deps, the committed-state agent_record property,
and write_scope/WriteTransaction lifecycle behavior."""
import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from pytest_mock import MockerFixture
from pydantic import ValidationError
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from agent.deps import AgentDeps, AgentRecordDTO, _deps_token, build_deps
from agent.factory import get_or_create_agent_app_state
from agent.types import AgentAppState, AgentLockedError, AgentNotFoundError

from conftest import SAMPLE_AGENT_CONFIG, make_deps, make_record, make_ro_engine
from db.models import AgentRecord, MemoryBlockRecord


# --- AgentDeps construction ---

# Constructor-guard tests never touch the engines, so plain objects stand in for both.
# cast records that the junk types are deliberate rather than an oversight.
_JUNK_ENGINES = cast(tuple[Any, Any], (object(), object()))

# AgentRecord columns that are bookkeeping rather than agent-visible state (see
# test_fields_match_agent_table_columns).
_AUDIT_COLUMNS = ["created_at", "updated_at"]


class TestAgentDepsConstruction:
    """Constructor guard: required fields and the factory token."""

    @pytest.mark.parametrize("missing_field", ["rw_engine", "ro_engine", "agent_record"])
    def test_requires_field(self, missing_field: str):
        """AgentDeps should raise TypeError when a required constructor argument is missing."""
        all_fields = {
            "rw_engine": object(),
            "ro_engine": object(),
            "agent_record": MagicMock(),
            "_token": _deps_token,
        }
        del all_fields[missing_field]

        with pytest.raises(TypeError):
            AgentDeps(**all_fields)

    def test_factory_guard_blocks_direct_construction(self):
        """AgentDeps must be constructed via build_deps or with the factory token."""
        with pytest.raises(RuntimeError, match="must be constructed via build_deps"):
            AgentDeps(*_JUNK_ENGINES, MagicMock())


# --- deps.agent_record: the committed-state DTO ---


async def committed_state(engine) -> AgentRecordDTO:
    """Read the agent row through a FRESH session, as a DTO — proves what actually persisted."""
    async with AsyncSession(engine) as session:
        record = (await session.execute(select(AgentRecord))).scalar_one()
        return AgentRecordDTO.model_validate(record)


class WriteScopeTestBase:
    """Scope-opening helpers shared by the agent_record and write_scope test groups.

    Both groups pin ordering and exit behaviour against scopes that are open but not
    yet committed, so the holder and runner helpers live here rather than in either class.
    """

    @asynccontextmanager
    async def hold_write_scope(self, deps: AgentDeps, mutations: dict[str, Any]):
        """Open a write scope in another task, apply `mutations`, hold it until the block exits.

        Gives tests a scope that is open but not yet committed, so ordering and visibility can
        be pinned against it without sleeps. The holder is always released and awaited on exit,
        even if the body raises.
        """
        on_open, release = asyncio.Event(), asyncio.Event()

        async def holder() -> None:
            async with deps.write_scope() as txn:
                for field, value in mutations.items():
                    setattr(txn.agent_record, field, value)
                on_open.set()
                await release.wait()

        task = asyncio.create_task(holder())
        await on_open.wait()
        try:
            yield
        finally:
            release.set()
            await task

    async def run_in_write_scope(self, deps: AgentDeps, mutate, raise_in_body: bool) -> None:
        """Run `mutate(txn)` inside a write scope, optionally raising the shared deliberate error.

        Lets exit-parametrized tests share one scope body; the deliberate exception is
        wrapped in pytest.raises so it fails only if the scope lets it escape unraised.
        """
        if raise_in_body:
            with pytest.raises(RuntimeError, match="deliberate"):
                async with deps.write_scope() as txn:
                    await mutate(txn)
                    raise RuntimeError("deliberate")
        else:
            async with deps.write_scope() as txn:
                await mutate(txn)


class TestAgentRecord(WriteScopeTestBase):
    """deps.agent_record: the committed-state read surface."""

    @staticmethod
    def make_direct_deps() -> AgentDeps:
        """AgentDeps built directly with the factory token — for the sync-readability test."""
        return AgentDeps(*_JUNK_ENGINES, make_record(), _token=_deps_token)

    async def test_equals_full_committed_round_trip(self, agent_deps, agent_record):
        """agent_record must expose EVERY column of the row, not just the ones a test remembers."""
        assert agent_deps.agent_record == AgentRecordDTO.model_validate(agent_record)

    def test_readable_from_plain_sync_code(self):
        """agent_record is plain committed data — it must never need a loop, session, or lock."""
        deps = self.make_direct_deps()
        assert deps.agent_record == AgentRecordDTO.model_validate(make_record())

    async def test_raises_for_owning_task_inside_write_scope(self, agent_deps):
        """The scope's own task must read in-flight state via txn.agent_record, not deps.agent_record."""
        async with agent_deps.write_scope():
            with pytest.raises(RuntimeError, match="write scope"):
                _ = agent_deps.agent_record

    async def test_hides_uncommitted_writes_from_other_tasks(self, agent_deps):
        """A task outside the scope sees the last COMMITTED state, never the holder's in-scope writes."""
        async with self.hold_write_scope(agent_deps, {"context_window_start": 999}):
            async def reader() -> int:
                return agent_deps.agent_record.context_window_start

            observed = await asyncio.create_task(reader())
        assert observed == 0  # the committed default — the holder's in-scope 999 stayed invisible

    @pytest.mark.parametrize(
        "raise_in_body, expected_start",
        [(False, 123), (True, 0)],
        ids=["normal_exit_shows_new_values", "exception_exit_keeps_old_values"],
    )
    async def test_after_scope_exit(self, agent_deps, raise_in_body, expected_start):
        """The committed-state swap is all-or-nothing: exception exits leave the old values."""
        async def mutate(txn) -> None:
            txn.agent_record.context_window_start = 123

        await self.run_in_write_scope(agent_deps, mutate, raise_in_body)
        assert agent_deps.agent_record.context_window_start == expected_start


# --- write_scope / WriteTransaction ---


class TestWriteScope(WriteScopeTestBase):
    """write_scope/WriteTransaction lifecycle: persistence, exit paths, and lock behaviour."""

    @pytest.fixture
    def short_write_lock_timeout(self, monkeypatch):
        """Cap the write-lock timeout so a leaked lock fails in ~1s instead of hanging the 60s default."""
        monkeypatch.setattr("agent.deps.WRITE_LOCK_TIMEOUT_SECONDS", 1)

    async def test_write_persists_through_txn_agent_record(self, agent_deps, test_engine):
        """A txn.agent_record write is visible in-scope, after the scope, and from a fresh session."""
        async with agent_deps.write_scope() as txn:
            txn.agent_record.context_window_start = 99
            assert txn.agent_record.context_window_start == 99

        assert agent_deps.agent_record.context_window_start == 99
        assert (await committed_state(test_engine)).context_window_start == 99

    async def test_concurrent_scopes_do_not_lose_updates(self, agent_deps, test_engine):
        """Writer 2's scope must start from writer 1's committed row — no snapshot clobbering."""
        order: list[str] = []
        w1_open, w1_release, w2_started = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def writer1() -> None:
            async with agent_deps.write_scope() as txn:
                txn.agent_record.context_window_start = 100
                order.append("w1_entered")
                w1_open.set()
                await w1_release.wait()
            order.append("w1_committed")

        async def writer2() -> None:
            await w1_open.wait()
            order.append("w2_started")
            w2_started.set()
            async with agent_deps.write_scope() as txn:
                order.append("w2_entered")
                txn.agent_record.compaction_warning_fired = True

        first = asyncio.create_task(writer1())
        second = asyncio.create_task(writer2())
        try:
            await w1_open.wait()
            await w2_started.wait()
        finally:
            # Idempotent: signals the holder to exit even if a wait above failed.
            w1_release.set()
            await asyncio.gather(first, second)

        assert order == ["w1_entered", "w2_started", "w1_committed", "w2_entered"]
        committed = await committed_state(test_engine)
        assert committed.context_window_start == 100
        assert committed.compaction_warning_fired is True

    async def test_nested_write_scope_raises_immediately(self, agent_deps, monkeypatch):
        """Nesting must fail loudly at once, not deadlock or burn the (long) lock timeout."""
        monkeypatch.setattr("agent.deps.WRITE_LOCK_TIMEOUT_SECONDS", 5)
        async with agent_deps.write_scope() as txn:
            txn.agent_record.context_window_start = 42
            start = time.monotonic()
            with pytest.raises(RuntimeError, match="nested write_scope"):
                async with agent_deps.write_scope():
                    pass
            elapsed = time.monotonic() - start
        assert elapsed < 1.0  # raised at once — the monkeypatched timeout is 5s

        assert agent_deps.agent_record.context_window_start == 42  # outer scope committed its own write
        async with agent_deps.write_scope() as txn:
            txn.agent_record.compaction_warning_fired = True
        assert agent_deps.agent_record.compaction_warning_fired is True  # a later scope works normally

    async def test_wait_timeout_raises_with_agent_id(self, agent_deps, monkeypatch):
        """A waiter that exceeds the lock timeout gets a loud error naming the agent, then gives up."""
        monkeypatch.setattr("agent.deps.WRITE_LOCK_TIMEOUT_SECONDS", 0.05)
        agent_id = agent_deps.agent_record.id
        async with self.hold_write_scope(agent_deps, {"compaction_warning_fired": True}):
            start = time.monotonic()
            with pytest.raises(RuntimeError, match="timeout") as exc_info:
                async with agent_deps.write_scope():
                    pass
            elapsed = time.monotonic() - start

        assert elapsed >= 0.05
        assert elapsed < 0.5
        assert agent_id in str(exc_info.value)
        assert agent_deps.agent_record.compaction_warning_fired is True  # the holder finished normally

    async def test_failed_scope_saves_nothing_and_releases_lock(self, agent_deps, test_engine, short_write_lock_timeout):
        """An exception exit must be a full rollback AND free the lock for the next scope."""
        async with agent_deps.write_scope() as txn:
            txn.agent_record.context_window_start = 5

        async def mutate(txn) -> None:
            txn.agent_record.context_window_start = 999

        await self.run_in_write_scope(agent_deps, mutate, raise_in_body=True)

        assert agent_deps.agent_record.context_window_start == 5
        assert (await committed_state(test_engine)).context_window_start == 5

        start = time.monotonic()
        async with agent_deps.write_scope() as txn:
            txn.agent_record.context_window_start = 6
        assert time.monotonic() - start < 0.5  # entered without waiting — the lock was released
        assert agent_deps.agent_record.context_window_start == 6

    async def test_cancelled_holder_saves_nothing_and_releases_lock(self, agent_deps, test_engine, short_write_lock_timeout):
        """Cancelling a parked scope holder must not wedge the lock or persist partial writes."""
        on_open = asyncio.Event()

        async def holder() -> None:
            async with agent_deps.write_scope() as txn:
                txn.agent_record.context_window_start = 12345
                on_open.set()
                await asyncio.Event().wait()  # never set — the test cancels the task instead

        holder_task = asyncio.create_task(holder())
        await on_open.wait()
        holder_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await holder_task

        assert agent_deps.agent_record.context_window_start == 0
        assert (await committed_state(test_engine)).context_window_start == 0

        async with agent_deps.write_scope() as txn:  # enters without waiting — lock was released
            txn.agent_record.context_window_start = 1
        assert agent_deps.agent_record.context_window_start == 1

    @pytest.mark.parametrize(
        "exit_normally",
        [True, False],
        ids=["normal_exit", "exception_exit"],
    )
    async def test_txn_agent_record_raises_after_scope_closes(self, agent_deps, exit_normally):
        """The scope's record must not be usable after commit OR rollback — it cannot escape."""
        captured: dict[str, Any] = {}

        async def capture(txn) -> None:
            captured["txn"] = txn

        await self.run_in_write_scope(agent_deps, capture, raise_in_body=not exit_normally)
        with pytest.raises(RuntimeError):
            _ = captured["txn"].agent_record

    @pytest.mark.parametrize(
        "raise_in_body, expected_blocks",
        [(False, 1), (True, 0)],
        ids=["committed_with_scope", "rolled_back_with_scope"],
    )
    async def test_txn_session_rows_follow_scope_outcome(self, agent_deps, test_engine, raise_in_body, expected_blocks):
        """Rows written via txn.session share the scope's fate: committed together or not at all."""
        agent_id = agent_deps.agent_record.id

        async def add_block(txn) -> None:
            # TODO(block-row-factory): a shared conftest builder for test block rows would also serve
            # the older inline MemoryBlockRecord constructions in tests.
            txn.session.add(
                MemoryBlockRecord(
                    agent_id=agent_id,
                    label="via-session",
                    description="",
                    content="body",
                    char_limit=100,
                    position=0,
                )
            )

        await self.run_in_write_scope(agent_deps, add_block, raise_in_body)

        async with AsyncSession(test_engine) as session:
            blocks = (await session.execute(select(MemoryBlockRecord))).scalars().all()
        assert len(blocks) == expected_blocks
        if expected_blocks:
            assert blocks[0].label == "via-session"

    async def test_agent_config_round_trips_through_txn_agent_record_and_db(self, agent_deps, test_engine):
        """AgentConfig survives the DTO/DB round trip field-for-field, not just by identity."""
        new_config = SAMPLE_AGENT_CONFIG.model_copy(update={"soft_compaction_limit": 555})
        async with agent_deps.write_scope() as txn:
            txn.agent_record.agent_config = new_config

        assert agent_deps.agent_record.agent_config == new_config
        assert (await committed_state(test_engine)).agent_config == new_config
# --- AgentRecordDTO ---


class TestAgentRecordDTO:
    """The committed-state DTO handed out by deps.agent_record."""

    @pytest.mark.parametrize("field", list(AgentRecordDTO.model_fields))
    def test_fields_are_frozen(self, field):
        """No caller may mutate shared committed state through the DTO."""
        dto = AgentRecordDTO.model_validate(make_record())
        with pytest.raises(ValidationError):
            setattr(dto, field, 1)

    def test_fields_match_agent_table_columns(self):
        """A column added to AgentRecord without a DTO counterpart must fail here."""
        expected = set(AgentRecord.__table__.columns.keys()) - set(_AUDIT_COLUMNS)
        assert set(AgentRecordDTO.model_fields) == expected


# --- read_scope ---


class TestReadScope:
    """read_scope never touches agent state."""

    async def test_ro_session_refuses_writes(self, agent_deps):
        """The ro engine is the runtime write guard — a write through read_scope must fail."""
        async with agent_deps.read_scope() as ro_session:
            with pytest.raises(Exception, match="attempt to write a readonly database"):
                await ro_session.execute(
                    insert(AgentRecord).values(name="nope", agent_config=SAMPLE_AGENT_CONFIG)
                )

    async def test_nested_read_scope_returns_committed_rows(self, agent_deps):
        """A read_scope opened inside a write scope (same task) works and sees committed rows."""
        agent_id = agent_deps.agent_record.id
        async with agent_deps.write_scope():
            async with agent_deps.read_scope() as ro_session:
                rows = (await ro_session.execute(select(AgentRecord))).scalars().all()
        assert [row.id for row in rows] == [agent_id]


# --- build_deps helpers ---

NONEXISTENT_AGENT_ID = "nonexistent-agent-id-12345"


def create_spied_lock(agent_id: str, agent_app_state_reg: dict, mocker: MockerFixture) -> asyncio.Lock:
    """Create a lock, register it in an AgentAppState slot, and spy on acquire/release."""
    lock = asyncio.Lock()
    agent_app_state_reg[agent_id] = AgentAppState(lock=lock)
    mocker.spy(lock, "acquire")
    mocker.spy(lock, "release")
    return lock


def assert_lock_acquired_and_released(lock: asyncio.Lock) -> None:
    """Assert acquire and release were each called exactly once."""
    # mocker.spy swaps in a MagicMock, which static analysis still sees as the bound method.
    assert cast(MagicMock, lock.acquire).call_count == 1
    assert cast(MagicMock, lock.release).call_count == 1


@pytest.fixture
def agent_app_state(agent_record: AgentRecord, agent_app_state_reg: dict) -> AgentAppState:
    """Get or create the AgentAppState for the test agent."""
    return get_or_create_agent_app_state(agent_app_state_reg, agent_record.id)


# --- build_deps tests ---


@pytest.mark.asyncio
class TestBuildDeps:
    """Standard-args build_deps tests (single agent, agent_record + agent_app_state fixtures)."""

    @pytest.fixture(autouse=True)
    def _setup(self, agent_record: AgentRecord, agent_app_state: AgentAppState, test_engine):
        self.agent_record = agent_record
        self.agent_app_state = agent_app_state
        self.test_engine = test_engine

    def _deps(self, **kwargs):
        """build_deps with this test's standard args."""
        return build_deps(
            self.agent_record.id, self.agent_app_state,
            self.test_engine, make_ro_engine(self.test_engine),
            **kwargs,
        )

    async def test_yields_deps_with_expected_fields(self):
        """build_deps should yield AgentDeps exposing the row as a committed-state DTO."""
        async with self._deps() as deps:
            assert isinstance(deps, AgentDeps)
            assert deps.agent_record == AgentRecordDTO.model_validate(self.agent_record)

    async def test_acquires_and_releases_lock(self):
        """build_deps should acquire lock before yield, release after exit."""
        lock = self.agent_app_state.lock
        assert not lock.locked()

        async with self._deps():
            assert lock.locked()

        assert not lock.locked()

    async def test_concurrent_same_agent_blocks(self):
        """Second concurrent call on same agent_id should block until first exits."""
        execution_order = []

        async def first_caller():
            async with self._deps():
                execution_order.append("first_entered")
                await asyncio.sleep(0.05)
                execution_order.append("first_exiting")

        async def second_caller():
            await asyncio.sleep(0.01)
            async with self._deps():
                execution_order.append("second_entered")

        await asyncio.gather(first_caller(), second_caller())
        assert execution_order == ["first_entered", "first_exiting", "second_entered"]

    @pytest.mark.parametrize("timeout,min_elapsed,max_elapsed", [
        (0.01, 0.0, 0.5),   # fast — just assert it doesn't block
        (1.0,  0.8, 2.5),   # roughly a second
    ])
    async def test_timeout_raises_agent_locked_error(self, timeout, min_elapsed, max_elapsed):
        """build_deps raises AgentLockedError after approximately the requested timeout."""
        await self.agent_app_state.lock.acquire()

        start = time.monotonic()
        with pytest.raises(AgentLockedError):
            async with self._deps(timeout=timeout):
                pass
        elapsed = time.monotonic() - start

        assert elapsed >= min_elapsed, f"Timed out too fast: {elapsed:.3f}s < {min_elapsed}s"
        assert elapsed < max_elapsed, f"Timed out too slow: {elapsed:.3f}s >= {max_elapsed}s"


class TestBuildDepsLockAndCancelBehavior:
    """Verifies lock acquire/release (via spy) and cancel_requested clearing on teardown.

    Spy slot is pre-populated in the registry before build_deps is called.
    Tests cover both normal and exception exit paths.
    """

    @pytest.fixture(autouse=True)
    def _setup(
        self,
        agent_record: AgentRecord,
        agent_app_state_reg: dict[str, AgentAppState],
        test_engine,
        mocker: MockerFixture,
    ):
        self.lock = create_spied_lock(agent_record.id, agent_app_state_reg, mocker)
        self.agent_app_state = agent_app_state_reg[agent_record.id]
        self.cancel_requested = self.agent_app_state.cancel_requested
        self.agent_id = agent_record.id
        self.test_engine = test_engine

    @pytest.mark.asyncio
    async def test_normal_exit_releases_lock_and_clears_cancel(self):
        """build_deps should release the lock and clear a pending cancel on normal exit."""
        self.cancel_requested.set()

        async with build_deps(self.agent_id, self.agent_app_state, self.test_engine, make_ro_engine(self.test_engine)):
            assert self.lock.locked()

        assert_lock_acquired_and_released(self.lock)
        assert not self.cancel_requested.is_set()

    @pytest.mark.asyncio
    async def test_exception_exit_releases_lock_and_clears_cancel(self):
        """build_deps should release the lock and clear a pending cancel even if an exception is raised."""
        self.cancel_requested.set()

        with pytest.raises(RuntimeError):
            async with build_deps(self.agent_id, self.agent_app_state, self.test_engine, make_ro_engine(self.test_engine)):
                raise RuntimeError("Intentional test error")

        assert_lock_acquired_and_released(self.lock)
        assert not self.cancel_requested.is_set()


@pytest.mark.asyncio
async def test_build_deps_raises_releases_lock_and_clears_cancel_on_fetch_failure(
    agent_app_state_reg: dict,
    test_engine,
    mocker: MockerFixture,
):
    """build_deps should raise for unknown agent_id AND release lock and clear cancel on failure.

    Design decision: lock-then-fetch. The lock must be acquired BEFORE the DB fetch
    to prevent concurrent runs from seeing stale state. This means if the fetch fails,
    the lock was already acquired and must be released via try/finally.
    Uses NONEXISTENT_AGENT_ID (no agent_record fixture) — kept standalone for that reason.
    """
    lock = create_spied_lock(NONEXISTENT_AGENT_ID, agent_app_state_reg, mocker)
    app_state = agent_app_state_reg[NONEXISTENT_AGENT_ID]

    cancel_requested = app_state.cancel_requested
    cancel_requested.set()

    with pytest.raises(AgentNotFoundError):
        async with build_deps(NONEXISTENT_AGENT_ID, app_state, test_engine, make_ro_engine(test_engine)) as deps:
            pass

    assert_lock_acquired_and_released(lock)
    assert not cancel_requested.is_set()


@pytest.mark.asyncio
async def test_build_deps_concurrent_different_agents_no_block(
    agent_app_state_reg: dict,
    session: AsyncSession,
    test_engine,
):
    """
    Concurrent calls on different agent_ids should not block each other.
    """
    # Create two agents for this test
    agent_a = AgentRecord(
        name="agent-a",
        agent_config=SAMPLE_AGENT_CONFIG,
        system_instructions="Agent A",
    )
    agent_b = AgentRecord(
        name="agent-b",
        agent_config=SAMPLE_AGENT_CONFIG,
        system_instructions="Agent B",
    )
    session.add_all([agent_a, agent_b])
    await session.commit()
    await session.refresh(agent_a)
    await session.refresh(agent_b)

    app_state_a = get_or_create_agent_app_state(agent_app_state_reg, agent_a.id)
    app_state_b = get_or_create_agent_app_state(agent_app_state_reg, agent_b.id)

    execution_order = []

    async def caller_a():
        async with build_deps(agent_a.id, app_state_a, test_engine, make_ro_engine(test_engine)):
            execution_order.append("a_entered")
            await asyncio.sleep(0.05)
            execution_order.append("a_exiting")

    async def caller_b():
        await asyncio.sleep(0.01)  # Small delay so A enters first
        async with build_deps(agent_b.id, app_state_b, test_engine, make_ro_engine(test_engine)):
            execution_order.append("b_entered")
            await asyncio.sleep(0.01)
            execution_order.append("b_exiting")

    await asyncio.gather(caller_a(), caller_b())

    # B should enter while A is still holding its lock (different agents, no blocking)
    assert execution_order.index("b_entered") < execution_order.index("a_exiting")


# --- end build_deps tests ---
