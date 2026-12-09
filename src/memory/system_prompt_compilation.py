"""
System prompt compilation — assembles memory blocks into the full system prompt.

compile_system_prompt(txn) — builds prompt from blocks, stores in txn.agent_record.compiled_system_prompt
get_system_prompt(ctx) — returns cached prompt for Pydantic AI instructions param
TODO: More instances of accessing db directly rather than going through the agent_record on deps.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.deps import AgentDeps, WriteTransaction
from db.models import MemoryBlockRecord, utcnow
from db.connection import ReadOnlySession
from memory.block_crud import get_blocks
from pydantic_ai import RunContext


def _format_block(block: MemoryBlockRecord) -> str:
    """Format a single memory block as XML."""
    return (
        f"<{block.label}>\n"
        f"<description>\n{block.description}\n</description>\n"
        f"<metadata>\n"
        f"chars_current: {len(block.content)}\n"
        f"chars_limit: {block.char_limit}\n"
        f"lines_current: {len(block.content.splitlines())}\n"
        f"</metadata>\n"
        f"<content>\n{block.content}\n</content>\n"
        f"</{block.label}>"
    )


async def compile_system_prompt(txn: WriteTransaction) -> None:
    """
    Assemble memory blocks into txn.agent_record.compiled_system_prompt.

    - Fetches all blocks for txn.agent_record.id via txn.session
    - Formats each block as XML with label, description, metadata, content
    - Prepends system_instructions wrapped in XML
    - Stores result in txn.agent_record.compiled_system_prompt
    - Updates txn.agent_record.sys_prompt_compiled_at

    Runs inside the caller's write scope (or a bootstrap transaction, e.g. agent
    creation). Agent state is read from txn.agent_record — never deps.agent_record — so
    same-scope writes are reflected: replace_system_instructions compiles from the
    NEW instructions it just set, and block changes from the same scope are visible.
    """
    # Cast to ReadOnlySession even though its not, only way to use caller's session is violate RO rule here.
    blocks = await get_blocks(ReadOnlySession(txn.session), txn.agent_record.id)

    # Build prompt: system_instructions first, then blocks
    parts = [f"<system_instructions>\n{txn.agent_record.system_instructions}\n</system_instructions>"]

    for block in blocks:
        parts.append(_format_block(block))

    # Store result
    txn.agent_record.compiled_system_prompt = "\n".join(parts)
    txn.agent_record.sys_prompt_compiled_at = utcnow()


async def get_system_prompt(ctx: RunContext[AgentDeps]) -> str:
    """
    Return cached compiled_system_prompt for Pydantic AI instructions param.

    Registered as the pydantic-ai instructions callback — always called with RunContext.
    For direct access, use deps.agent_record.compiled_system_prompt instead.

    - Returns agent.compiled_system_prompt ("" when never compiled — column default)
    - Does NOT recompile — that's deferred compilation
    """
    return ctx.deps.agent_record.compiled_system_prompt
