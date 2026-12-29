"""
Tests for agent CRUD operations (agent/crud.py)
"""
import json
import uuid

import pytest
import pytest_asyncio
from pydantic_ai.tools import ToolDefinition
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from agent.types import ContextStatus
from agent.crud import (
    create_agent_record,
    get_agent_record,
    get_agent_record_by_name,
    get_context_status,
    replace_agent_config,
    replace_system_instructions,
    tool_defs_wire_bytes,
)
from agent.deps import AgentDeps
from conftest import (
    DBTestBase,
    SAMPLE_AGENT_CONFIG,
    commit_and_detach_fixture_record,
    make_message_record,
)
from db.connection import ReadOnlySession
from db.models import AgentRecord, MessageRecord, SystemPromptSnapshot, ToolDefinitionSnapshot
from messages.messages import (
    _ensure_content_snapshotted,
    _ensure_tool_definition_snapshotted,
    _tool_definitions_json,
    load_messages,
)


# --- create_agent_record tests ---

class TestCreateAgentRecord(DBTestBase):
    """Tests share the same setup: one created record per test."""

    @pytest_asyncio.fixture(autouse=True)
    async def created_record(self, session: AsyncSession):
        self.record = await create_agent_record(
            session, "test-agent", "You are helpful.", SAMPLE_AGENT_CONFIG
        )
        # create_agent_record flushes only; publish it so the read path (its own
        # connection) can see the row, exactly as prod does before anything queries it.
        self.record = await commit_and_detach_fixture_record(session, self.record)

    async def assert_record_as_expected(self, record_to_check):
        assert uuid.UUID(record_to_check.id)  # raises ValueError if not a valid UUID
        assert record_to_check.name == "test-agent"
        assert record_to_check.system_instructions == "You are helpful."
        assert record_to_check.agent_config == SAMPLE_AGENT_CONFIG
        assert record_to_check.context_window_start == 0
        assert await load_messages(self.ro_session, self.record.id) == []

    async def test_returns_agent_record_with_correct_fields(self):
        """Returned record has expected values — UUID valid, fields match inputs, no history, expected config"""
        await self.assert_record_as_expected(self.record)

    async def test_config_and_data_survive_db_round_trip(self):
        """Record is actually flushed to DB and config deserializes correctly on re-fetch."""
        record_id = self.record.id
        # Read through the read path: no identity map to hit, so this is a real DB read.
        fetched = await get_agent_record(self.ro_session, record_id)
        assert fetched is not None
        await self.assert_record_as_expected(fetched)


# --- get_agent_record / get_agent_record_by_name tests ---
#
# Both functions return AgentRecord | None based on a lookup key.
# Parametrized to test both via the same test logic.

_GET_AGENT_FUNCTIONS = [
    pytest.param(
        get_agent_record,
        lambda r: r.id,
        "nonexistent-id",
        id="by_id",
    ),
    pytest.param(
        get_agent_record_by_name,
        lambda r: r.name,
        "nonexistent-name",
        id="by_name",
    ),
]


@pytest.mark.parametrize("get_fn,key_extractor,unknown_key", _GET_AGENT_FUNCTIONS)
class TestGetAgentRecordFunctions(DBTestBase):
    """Tests for get_agent_record and get_agent_record_by_name."""

    async def test_returns_record_for_known_key(self, agent_record, get_fn, key_extractor, unknown_key):
        result = await get_fn(self.ro_session, key_extractor(agent_record))
        assert isinstance(result, AgentRecord)
        assert result.id == agent_record.id
        assert result.name == agent_record.name
        assert result.agent_config == agent_record.agent_config
        assert result.system_instructions == agent_record.system_instructions

    async def test_returns_none_for_unknown_key(self, get_fn, key_extractor, unknown_key):
        result = await get_fn(self.ro_session, unknown_key)
        assert result is None


# --- replace function tests ---
#
# Common behaviors (commits, round-trip) are tested via parametrization.
# Function-specific behaviors have their own test classes.
#
# Not-found guarantee: replace_* functions take AgentDeps, which proves the agent exists.
# AgentNotFoundError is raised by AgentFactory.build_deps before deps are ever constructed —
# tested in tests/agent/test_factory.py, not here.


# Parametrization data for common replace-function behaviors
# param args: "replace_fn,new_value,attr_name"
_REPLACE_FUNCTIONS = [
    pytest.param(
        replace_agent_config,
        SAMPLE_AGENT_CONFIG.model_copy(update={"soft_compaction_limit": 7777}),
        "agent_config",
        id="replace_agent_config",
    ),
    pytest.param(
        replace_system_instructions,
        "New instructions for test.",
        "system_instructions",
        id="replace_system_instructions",
    ),
]

@pytest.mark.parametrize("replace_fn,new_value,attr_name", _REPLACE_FUNCTIONS)
class TestReplaceFunctionCommonBehaviors:
    """Common behaviors shared by all replace_* functions."""

    async def test_updates_db_and_returns_new_value(
        self, ro_session: ReadOnlySession, agent_record, agent_deps: AgentDeps, replace_fn, new_value, attr_name
    ):
        """Replace functions update DB and return the new value."""
        agent_id = agent_record.id  # capture before expire — post-expire attr access triggers async lazy load
        result = await replace_fn(agent_deps, new_value)

        assert result == new_value
        # agent_record is detached (conftest expunges) — get_agent_record fetches fresh
        refreshed = await get_agent_record(ro_session, agent_id)
        assert refreshed is not None
        assert getattr(refreshed, attr_name) == new_value


class TestReplaceAgentConfig:
    """Function-specific tests for replace_agent_config."""

    @pytest.mark.parametrize("limit_delta,reset_expected", [
        (1,  True),   # limit raised  → fresh warning needed for new uncovered zone
        (0,  False),  # limit unchanged → no new uncovered zone
        (-1, False),  # limit lowered  → compaction fires sooner, consolidation already covers it
    ])
    async def test_compaction_warning_reset_depends_on_limit_direction(
        self,
        agent_record,
        agent_deps: AgentDeps,
        limit_delta: int,
        reset_expected: bool,
    ):
        """compaction_warning_fired is reset only when soft_compaction_limit is raised."""
        async with agent_deps.write_scope() as txn:
            txn.agent_record.compaction_warning_fired = True
        new_limit = SAMPLE_AGENT_CONFIG.soft_compaction_limit + limit_delta
        new_config = SAMPLE_AGENT_CONFIG.model_copy(update={"soft_compaction_limit": new_limit})

        await replace_agent_config(agent_deps, new_config)

        assert agent_deps.agent_record.compaction_warning_fired is not reset_expected


class TestReplaceSystemInstructions:
    """Function-specific tests for replace_system_instructions."""

    async def test_triggers_recompilation(self, ro_session: ReadOnlySession, agent_record, agent_deps: AgentDeps):
        """System prompt is recompiled after updating instructions."""
        agent_id = agent_record.id  # capture before expire — post-expire attr access triggers async lazy load
        new_instructions = "You are a helpful assistant who loves cats."

        await replace_system_instructions(agent_deps, new_instructions)

        # agent_record is detached (conftest expunges) — get_agent_record fetches fresh
        refreshed = await get_agent_record(ro_session, agent_id)
        assert refreshed is not None
        assert refreshed.compiled_system_prompt is not None
        assert new_instructions in refreshed.compiled_system_prompt


# --- Context status tests ---

# What get_context_status reports for an agent with nothing measured in the window.
NOTHING_MEASURED = ContextStatus(
    total_tokens=None, sys_prompt_bytes=None, tool_defs_bytes=None, stale=False
)


def measured(
    total_tokens: int, sys_prompt_bytes: int = 0, tool_defs_bytes: int = 0, *, stale: bool = False
) -> ContextStatus:
    """The status of an agent whose window holds a measured response.

    The stub snapshots are empty, so a test that does not care about prompt or tool bytes
    gets zeros; a test that does passes them.
    """
    return ContextStatus(
        total_tokens=total_tokens,
        sys_prompt_bytes=sys_prompt_bytes,
        tool_defs_bytes=tool_defs_bytes,
        stale=stale,
    )


def _tool_defs_snapshot(*tools: ToolDefinition) -> str:
    """Content of a stored tool-definition snapshot, serialized by the production writer.

    Building this by hand would let the fixtures drift from the stored shape while the
    projection tests kept agreeing with them.
    """
    return _tool_definitions_json(list(tools))


def _without_field(content: str, field: str) -> str:
    """Stored content with one field removed — the shape production cannot produce."""
    [definition] = json.loads(content)
    del definition[field]
    return json.dumps([definition], separators=(",", ":"))


def _single_tool_def_snapshot(name: str) -> str:
    """Content of a stored snapshot holding one tool with only the fields that are counted.

    A short name and an empty description/schema let tests assert exact byte counts by hand.
    """
    return _tool_defs_snapshot(ToolDefinition(name=name, description="", parameters_json_schema={}))


@pytest.mark.usefixtures("seed_stub_snapshots")
class TestGetContextStatus(DBTestBase):
    """get_context_status — composition from the agent's latest measured response.

    Message rows are inserted directly: these tests are about which row is chosen and how
    its recorded window start is interpreted. Persistence itself is covered by
    tests/messages/test_messages.py.
    """

    @pytest_asyncio.fixture(autouse=True)
    async def agent(self, agent_record: AgentRecord):
        self.record = agent_record
        # The row the window starts at. In prod the first message's window_start_msg_id is
        # its own id; rows built in these tests reference it by default to model an
        # uncompacted window.
        self.start_msg_id = str(uuid.uuid4())

    def message(self, seq_id: int, total_tokens: int | None = None, **overrides) -> MessageRecord:
        """A row in this agent's history, window-started by the first message unless overridden."""
        overrides.setdefault("window_start_id", self.start_msg_id)
        return make_message_record(self.record.id, seq_id, total_tokens, **overrides)

    def first_message(self, total_tokens: int | None = 100, **overrides) -> MessageRecord:
        """The message the window starts at — in prod, its own recorded window start."""
        return self.message(0, total_tokens, message_id=self.start_msg_id, **overrides)

    async def store_messages(self, *rows: MessageRecord) -> None:
        self.session.add_all(rows)
        await self.session.commit()

    async def store_snapshots(
        self,
        model: type[SystemPromptSnapshot] | type[ToolDefinitionSnapshot],
        *contents: str,
    ) -> list[str]:
        """Insert content-addressed snapshot rows; return their hashes, in order."""
        return [
            await _ensure_content_snapshotted(self.session, model, content) for content in contents
        ]

    async def delete_snapshot_row(self, model, snapshot_id: str) -> None:
        """Delete a snapshot row that a message still references — broken referential
        integrity, which no write path can produce while FK enforcement is on.

        SQLite applies PRAGMA foreign_keys per connection and ignores it inside a
        transaction, so this takes a fresh connection, puts it in autocommit, and turns
        enforcement off before the delete.
        """
        async with self.test_engine.connect() as conn:
            await conn.execution_options(isolation_level="AUTOCOMMIT")
            await conn.execute(text("PRAGMA foreign_keys=OFF"))
            await conn.execute(
                text(f"DELETE FROM {model.__tablename__} WHERE id = :id"), {"id": snapshot_id}
            )

    async def status(self, context_window_start: int = 0) -> ContextStatus:
        return await get_context_status(self.ro_session, self.record.id, context_window_start)

    async def test_no_messages_reports_nothing_measured(self):
        assert await self.status() == NOTHING_MEASURED

    async def test_uses_latest_response_not_latest_row(self):
        """Mid-run the newest row is a tool-return ModelRequest with no usage data."""
        latest_total = 250
        await self.store_messages(
            self.first_message(),
            self.message(1),
            self.message(2, latest_total),
            self.message(3),
        )

        assert await self.status() == measured(latest_total)

    async def test_a_cleared_agent_still_reports_its_last_measurement(self):
        """After /clear the pointer moves past every row, so the measured row is outside the
        window and there is no row at the pointer at all. The measurement is still the newest
        thing known about the agent: reported, and flagged stale rather than hidden."""
        last_seq_id = 1
        total_before_clear = 100
        await self.store_messages(
            self.first_message(total_tokens=total_before_clear),
            self.message(last_seq_id),  # an ordinary message, msg 0 was still the start
        )

        # /clear advances the pointer one past the newest row. Unlike the compaction case,
        # no row exists at the pointer, so staleness is decided against a missing start.
        assert await self.status(context_window_start=last_seq_id + 1) == measured(
            total_before_clear, stale=True
        )

    async def test_rows_without_usage_report_nothing_measured(self):
        """A run in progress: tool returns are persisted, but nothing has been measured."""
        await self.store_messages(self.first_message(total_tokens=None), self.message(1))

        assert await self.status() == NOTHING_MEASURED

    async def test_stale_when_the_measurement_predates_a_compaction(self):
        """Compaction advances the window start; rows persisted before it keep the old id, so
        their totals describe a window that no longer exists.

        Timeline: every row here is written while msg 0 is the window start, then the pointer
        moves to seq 1. The row that becomes the new start was itself written earlier, so it
        still records msg 0 — the pointer's id is nobody's recorded start, which is the
        forward direction compaction moves in.
        """
        compacted_at = 1  # the seq the window now starts at
        total_after = 500
        await self.store_messages(
            self.first_message(),
            self.message(compacted_at, message_id=str(uuid.uuid4())),  # the new window start
            self.message(compacted_at + 1, total_after),  # measured in the old window
        )

        assert await self.status(context_window_start=compacted_at) == measured(total_after, stale=True)

    async def test_byte_counts_come_from_the_measured_row_not_the_live_prompt(self):
        """A compaction recompile writes a new prompt; an older response was measured
        against the old one, so prompt and total must be read from the same row."""
        old_prompt, new_prompt = "old prompt", "x" * 500
        old_hash, new_hash = await self.store_snapshots(
            SystemPromptSnapshot, old_prompt, new_prompt
        )
        row_total = 100
        await self.store_messages(
            self.first_message(total_tokens=row_total, system_prompt_hash=old_hash),
            self.message(1, system_prompt_hash=new_hash),  # the live prompt has moved on
        )

        assert await self.status() == measured(
            row_total, sys_prompt_bytes=len(old_prompt.encode("utf-8"))
        )

    async def test_each_agent_reports_its_own_tool_snapshot(self):
        """Shared snapshot rows are resolved per agent — no bleed between agents."""
        short_hash, long_hash = await self.store_snapshots(
            ToolDefinitionSnapshot, _single_tool_def_snapshot("short"), _single_tool_def_snapshot("muchlongername")
        )
        other = await commit_and_detach_fixture_record(
            self.session,
            AgentRecord(name="other-agent", agent_config=SAMPLE_AGENT_CONFIG, system_instructions=""),
        )
        other_start = str(uuid.uuid4())
        short_total, long_total = 100, 200
        await self.store_messages(
            self.first_message(total_tokens=short_total, tool_definition_hash=short_hash),
            make_message_record(
                other.id, 0, long_total, window_start_id=other_start, message_id=other_start,
                tool_definition_hash=long_hash,
            ),
        )

        assert await self.status() == measured(short_total, tool_defs_bytes=len("short") + len("{}"))
        other_status = await get_context_status(self.ro_session, other.id, 0)
        assert other_status == measured(
            long_total, tool_defs_bytes=len("muchlongername") + len("{}")
        )

    @pytest.mark.parametrize(
        ("snapshot_model", "hash_field"),
        [
            pytest.param(SystemPromptSnapshot, "system_prompt_hash", id="system-prompt"),
            pytest.param(ToolDefinitionSnapshot, "tool_definition_hash", id="tool-definitions"),
        ],
    )
    async def test_a_message_whose_snapshot_is_missing_fails_loudly(
        self, snapshot_model, hash_field
    ):
        """Broken integrity is reported, not smoothed over: treating the agent as never
        measured instead would hide a corrupt DB behind a plausible-looking row.

        The message is stored intact and its snapshot deleted afterwards, because the state
        is unreachable through the write path — which is why it raises rather than adding a
        third 'unknown' state to the schema.
        """
        message = self.first_message()
        snapshot_id = getattr(message, hash_field)  # read before the commit expires the row
        await self.store_messages(message)

        await self.delete_snapshot_row(snapshot_model, snapshot_id)

        with pytest.raises(RuntimeError, match=rf"Agent {self.record.id!r}.*missing context snapshot"):
            await self.status()


class TestToolDefsWireBytes:
    """tool_defs_wire_bytes — projection to the fields providers actually receive."""

    def test_counts_only_wire_fields(self):
        content = _tool_defs_snapshot(
            ToolDefinition(
                name="fetch",
                description="Fetch a page.",
                parameters_json_schema={"type": "object"},
                return_schema={"type": "string"},
            )
        )

        assert tool_defs_wire_bytes("snap", content) == (
            len("fetch")                # name
            + len("Fetch a page.")      # description
            + len('{"type":"object"}')  # parameters schema, compacted
            # return_schema is stored but not counted because the include_return_schema flag is unset.
        )

    @pytest.mark.parametrize(
        ("flag", "expected"),
        [
            pytest.param(True, len("t") + len("{}") + len('{"type":"string"}'), id="sent"),
            pytest.param(False, len("t") + len("{}"), id="withheld"),
            pytest.param(None, len("t") + len("{}"), id="unset-defaults-to-withheld"),
        ],
    )
    def test_return_schema_is_counted_only_when_pydantic_ai_sends_it(self, flag, expected):
        """pydantic-ai honours include_return_schema per tool; the meter follows it."""
        content = _tool_defs_snapshot(
            ToolDefinition(
                name="t",
                description="",
                parameters_json_schema={},
                return_schema={"type": "string"},
                include_return_schema=flag,
            )
        )

        assert tool_defs_wire_bytes("snap", content) == expected

    def test_description_none_counts_as_empty_but_missing_raises(self):
        tool = ToolDefinition(name="t", description=None, parameters_json_schema={})
        explicit_none = _tool_defs_snapshot(tool)
        missing = _without_field(explicit_none, "description")

        assert tool_defs_wire_bytes("snap", explicit_none) == len("t") + len("{}")
        with pytest.raises(RuntimeError, match=r"snap.*description"):
            tool_defs_wire_bytes("snap", missing)

    def test_missing_field_fails_loudly_naming_snapshot_and_field(self):
        tool = ToolDefinition(name="t", description="d", parameters_json_schema={})
        content = _without_field(_tool_defs_snapshot(tool), "parameters_json_schema")

        with pytest.raises(RuntimeError, match=r"snapshot-1.*parameters_json_schema"):
            tool_defs_wire_bytes("snapshot-1", content)

    def test_unicode_counts_bytes_not_characters(self):
        content = _tool_defs_snapshot(
            ToolDefinition(name="t", description="a → b", parameters_json_schema={})
        )

        assert tool_defs_wire_bytes("snap", content) == (
            len("t") + len("a → b".encode("utf-8")) + len("{}")
        )


class TestToolDefinitionSnapshotShape(DBTestBase):
    """Pins pydantic-ai's ToolDefinition shape and the projection's field list together.

    The content comes from the serializer that writes snapshots, so the stored shape is the
    real one rather than a hand-written approximation. What the projection counts from that
    shape is covered in TestToolDefsWireBytes; persistence is covered in
    tests/messages/test_messages.py.
    """

    async def test_an_agent_with_no_tools_stores_a_readable_snapshot(self):
        """A tool-less agent measures 0, not an error: '' would fail to parse and take down
        the status route for every agent, not just that one."""
        snapshot_id = await _ensure_tool_definition_snapshotted(self.session, [])
        snapshot = await self.session.get(ToolDefinitionSnapshot, snapshot_id)
        assert snapshot is not None

        assert snapshot.content == "[]"
        assert tool_defs_wire_bytes(snapshot_id, snapshot.content) == 0

    def test_stored_shape_is_the_expected_field_set(self):
        # The full stored shape, sent and unsent fields alike. A change here means
        # pydantic-ai changed ToolDefinition: decide for the new field whether a provider
        # receives it, then count it in tool_defs_wire_bytes or record why it is excluded.
        # Exact equality on purpose — a subset check would absorb additions without asking.
        expected_fields = {
            "name",
            "parameters_json_schema",
            "description",
            "outer_typed_dict_key",
            "strict",
            "sequential",
            "kind",
            "metadata",
            "annotations",            # framework-local behavior hints, not sent to providers
            "timeout",
            "durable",                # durable-execution placement, not sent to providers
            "ui_visibility",          # UI adapter visibility stamp, not sent to providers
            "defer_loading",
            "unless_native",
            "with_native",
            "tool_kind",
            "unless_tool_kind",       # local tool-collection dedup rule, not sent to providers
            "return_schema",
            "include_return_schema",
            "toolset_id",
            "capability_id",
            "description_authority",  # local trust/authority level, not sent to providers
        }

        tool = ToolDefinition(
            name="web_fetch",
            description="Fetch a page.",
            parameters_json_schema={"type": "object", "properties": {"url": {"type": "string"}}},
            return_schema={"type": "string"},
        )

        content = _tool_definitions_json([tool])

        assert set(json.loads(content)[0]) == expected_fields
