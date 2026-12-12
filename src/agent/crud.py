"""
Agent CRUD operations
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from sqlalchemy import exists, func, select
from sqlalchemy.ext.asyncio import AsyncSession

if TYPE_CHECKING:
    from agent.deps import AgentDeps

from agent.types import AgentConfig, ContextStatus
from db.models import AgentRecord, MessageRecord, SystemPromptSnapshot, ToolDefinitionSnapshot
from db.connection import ReadOnlySession
from memory.system_prompt_compilation import compile_system_prompt


async def get_agent_record(session: ReadOnlySession, agent_id: str) -> AgentRecord | None:
    """Load agent by ID. Returns None if not found."""
    return await session.get(AgentRecord, agent_id)


async def get_agent_record_by_name(session: ReadOnlySession, name: str) -> AgentRecord | None:
    """Load agent by name. Returns None if not found.

    Efficient single-row lookup — name has a unique constraint in the schema.
    """
    result = await session.execute(select(AgentRecord).where(AgentRecord.name == name))
    return result.scalar_one_or_none()


async def get_all_agents(session: ReadOnlySession) -> list[AgentRecord]:
    """Return all agents on the server."""
    result = await session.execute(select(AgentRecord))
    return list(result.scalars().all())


async def agent_exists(session: ReadOnlySession, agent_id: str) -> bool:
    """Return True if an agent with the given ID exists, without loading the full record. TODO: Unit test"""
    stmt = select(exists().where(AgentRecord.id == agent_id))
    result = await session.execute(stmt)
    return bool(result.scalar())


# --- Context status (read-only, for monitoring consumers) ---

def tool_defs_wire_bytes(snapshot_id: str, content: str) -> int:
    """UTF-8 bytes of a tool-definition snapshot's provider-visible content.

    Snapshots store dataclasses.asdict(ToolDefinition) — every field, including pydantic-ai
    bookkeeping that no provider sees (kind, sequential, defer_loading, toolset_id,
    capability_id, ...). Some of those are larger than the fields that are sent, so counting
    the whole snapshot overstates the wire payload; the distortion is worst for a tool whose
    return_schema is fat and whose description is short. Name, description and the parameter
    schema are always counted; the return schema only when pydantic-ai would send it, which
    it decides per tool via include_return_schema.

    The result is a floor rather than an exact figure: the provider's JSON envelope (the
    field names around the values) is not counted, and precisely how a given provider
    serialises a tool is not something this code can know. The aim is a stable, comparable
    measure of the part we control, not a tokenisation.

    The three required fields are subscripted, so a renamed field fails loudly rather than
    undercounting: snapshots are permanent, so rows written by an older pydantic-ai survive a
    schema change, and a silent miss would report a plausible wrong number. description is
    the one legitimately-optional field — MCP servers are not required to provide one, so
    None counts as empty while a missing key raises. The two return-schema fields are read
    with .get: they are conditional on the provider, and snapshots written before the feature
    existed do not carry them. The field-set canary in the tests is what catches a rename.
    """
    total = 0
    for definition in json.loads(content):
        try:
            name = definition["name"]
            description = definition["description"] or ""
            schema = definition["parameters_json_schema"]
        except KeyError as e:
            raise RuntimeError(
                f"Tool definition snapshot {snapshot_id!r} has an unexpected shape "
                f"(missing {e}). Did pydantic-ai's ToolDefinition change?"
            ) from e
        total += (
            len(name.encode())
            + len(description.encode())
            # ensure_ascii=False: count UTF-8 bytes like the fields above, not \uXXXX escapes.
            + len(json.dumps(schema, separators=(",", ":"), ensure_ascii=False).encode())
        )
        # pydantic-ai sends the return schema only when include_return_schema resolves true:
        # as a structured field for models with native support, otherwise injected into the
        # description as JSON text. .get because snapshots are permanent and some predate the
        # field — the shape canary in the tests is what catches a rename.
        return_schema = definition.get("return_schema")
        if definition.get("include_return_schema") and (return_schema is not None):
            total += len(json.dumps(return_schema, separators=(",", ":"), ensure_ascii=False).encode())
    return total


async def get_context_status(
    session: ReadOnlySession, agent_id: str, context_window_start: int
) -> ContextStatus:
    """Return one agent's context composition as of its most recent model response.

    The chosen row is the latest message carrying provider usage (total_tokens) for this
    agent. NON-NULL matters because within a run most rows are ModelRequests (tool returns,
    tool calls), which record no usage; selecting the newest row regardless would report
    "unknown" for the whole run even though the previous response measured it.

    Rows are NOT filtered by the current window. Compaction and /clear advance the pointer
    without deleting rows, and the last measured row remains the newest thing known about
    the agent; stale marks it as a last known reading rather than a current one. Filtering
    would instead hide it, reporting "never measured" for an agent that has run.

    An agent with no measured row at all — no messages yet, or only unmeasured ones — gets
    None for every figure.

    sys_prompt_bytes comes from octet_length: SQLite reads the length from the value
    header, so the query never loads the prompt itself. That is the difference between a
    constant-time read and one that scales with prompt size, which for real prompts is
    large. Requires SQLite >= 3.43.

    stale compares the window start recorded on that message against the window start in
    effect now. The message stores that pointer as an id while the agent holds it as a
    seq_id, so the current one is resolved by a subquery in the same statement: id-to-id
    comparison, one read, no second lookup that could see a different window.
    """
    # MessageRecord.seq_id is unique per agent, so this yields at most one row; a scalar
    # subquery silently takes the first row if it ever did not, which the uniqueness is
    # what rules out.
    current_window_start_id = (
        select(MessageRecord.id)
        .where(
            MessageRecord.agent_id == agent_id,
            MessageRecord.seq_id == context_window_start,
        )
        .scalar_subquery()
    )

    # Every column is labelled with the name the code below reads it by, so a mistake is
    # an AttributeError at that line rather than a silently swapped value — two ints in the
    # wrong positions produce a plausible wrong display and no error at all.
    result = await session.execute(
        select(
            MessageRecord.total_tokens.label("total_tokens"),
            MessageRecord.context_window_start_msg_id.label("stored_window_start_id"),
            func.octet_length(SystemPromptSnapshot.content).label("sys_prompt_bytes"),
            ToolDefinitionSnapshot.id.label("tool_defs_snapshot_id"),
            ToolDefinitionSnapshot.content.label("tool_defs_content"),
            current_window_start_id.label("current_window_start_id"),
        )
        .outerjoin(SystemPromptSnapshot, SystemPromptSnapshot.id == MessageRecord.system_prompt_hash)
        .outerjoin(ToolDefinitionSnapshot, ToolDefinitionSnapshot.id == MessageRecord.tool_definition_hash)
        .where(
            MessageRecord.agent_id == agent_id,
            MessageRecord.total_tokens.is_not(None),
        )
        .order_by(MessageRecord.seq_id.desc())
        .limit(1)
    )
    row = result.first()
    if row is None:
        return ContextStatus(
            total_tokens=None, sys_prompt_bytes=None, tool_defs_bytes=None, stale=False
        )

    if row.sys_prompt_bytes is None or row.tool_defs_snapshot_id is None or row.tool_defs_content is None:
        # Snapshot rows are permanent; a missing one means broken referential integrity.
        raise RuntimeError(
            f"Agent {agent_id!r} has a message referencing a missing context snapshot "
            f"(system prompt or tool definitions). The DB is inconsistent."
        )
    return ContextStatus(
        total_tokens=row.total_tokens,
        sys_prompt_bytes=row.sys_prompt_bytes,
        tool_defs_bytes=tool_defs_wire_bytes(row.tool_defs_snapshot_id, row.tool_defs_content),
        stale=row.stored_window_start_id != row.current_window_start_id,
    )


async def replace_agent_config(deps: AgentDeps, config: AgentConfig) -> AgentConfig:
    """Replace agent config in DB. Agent is already verified to exist via deps.

    Resets compaction_warning_fired when soft_compaction_limit is raised — ensures
    the agent gets a fresh warning as the new, larger uncovered zone accumulates.
    Lowering the limit does not reset: compaction will fire sooner, evicting content
    the agent already consolidated when the original warning fired.
    """
    async with deps.write_scope() as txn:
        # Compare against the row loaded at scope start (the current committed config).
        if config.soft_compaction_limit > txn.agent_record.agent_config.soft_compaction_limit:
            txn.agent_record.compaction_warning_fired = False
        txn.agent_record.agent_config = config
    return deps.agent_record.agent_config


async def replace_system_instructions(deps: AgentDeps, instructions: str) -> str:
    """Replace system instructions in DB and recompile. Agent is already verified to exist via deps."""
    async with deps.write_scope() as txn:
        txn.agent_record.system_instructions = instructions
        # compile_system_prompt reads txn.agent_record, so it compiles from the NEW instructions.
        await compile_system_prompt(txn)
    return deps.agent_record.system_instructions


async def create_agent_record(
    session: AsyncSession,
    name: str,
    system_instructions: str,
    config: AgentConfig,
) -> AgentRecord:
    """Create a new agent record and flush. Does NOT commit — caller controls
    the transaction boundary (when the agent becomes visible to other requests).
    """
    record = AgentRecord(name=name, system_instructions=system_instructions, agent_config=config)
    session.add(record)
    await session.flush()  # populate record.id
    return record
