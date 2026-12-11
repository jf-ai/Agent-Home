"""E2E tests for AgentDeps task safety against a live server.

Exercises committed-state invariants end to end: chat history persistence, system-prompt
recompilation, memory tools writing and reading through the model, and message-history
integrity after tool use. Requires an OPENROUTER_API_KEY (via .env or exported env).

Run with: pytest tests/e2e -m e2e
"""
import json
from datetime import datetime
from pathlib import Path

import httpx
import pytest

from tests.e2e.conftest import (
    assert_run_completed,
    get_or_create_agent,
    read_agent_row,
    reply_text,
    send_message,
)

MODEL = "openrouter:z-ai/glm-5.3-flash"


async def test_chat_history_and_recompile(
    live_server: str, client: httpx.AsyncClient, server_data_dir: Path
):
    """Chat turns persist in order, and recompilation refreshes the prompt without side effects."""
    agent_id = await get_or_create_agent(client, live_server, MODEL)

    row = read_agent_row(server_data_dir, agent_id)
    assert row["compiled_system_prompt"]  # compiled at creation, non-empty
    assert row["sys_prompt_compiled_at"] is not None
    assert row["context_window_start"] == 0  # no compaction has run
    assert not row["compaction_warning_fired"]

    events = await send_message(
        client, live_server, agent_id, "Reply with exactly the word pong and nothing else."
    )
    assert_run_completed(events, "first turn")

    events = await send_message(
        client, live_server, agent_id,
        "What word did I ask you to reply with in your previous message? Answer with only that word.",
    )
    assert_run_completed(events, "history recall turn")
    assert "pong" in reply_text(events).lower(), (
        f"agent lost chat history — reply was: {reply_text(events)!r}"
    )

    resp = await client.get(f"{live_server}/agents/{agent_id}/messages?full=true")
    resp.raise_for_status()
    messages = resp.json()["messages"]
    assert len(messages) == 4, f"expected 4 messages, got {len(messages)}: {messages}"
    assert [m["seq_id"] for m in messages] == [0, 1, 2, 3]
    assert [m["type"] for m in messages] == [
        "ModelRequest", "ModelResponse", "ModelRequest", "ModelResponse",
    ]

    resp = await client.post(f"{live_server}/agents/{agent_id}/recompile_system_prompt")
    resp.raise_for_status()
    assert resp.json() is True

    recompiled = read_agent_row(server_data_dir, agent_id)
    compiled_at_before = datetime.fromisoformat(row["sys_prompt_compiled_at"])
    compiled_at_after = datetime.fromisoformat(recompiled["sys_prompt_compiled_at"])
    assert compiled_at_after > compiled_at_before
    assert recompiled["compiled_system_prompt"]
    assert recompiled["context_window_start"] == 0
    assert not recompiled["compaction_warning_fired"]


async def test_memory_tools_write_and_read(
    live_server: str, client: httpx.AsyncClient, server_data_dir: Path
):
    """The model writes through memory tools, and every tool call is answered in the history.

    The block is pre-created via the API: memory_insert can only write into an EXISTING
    block (block creation is not exposed as a tool), so the model cannot fulfil "store in
    a new block" with the insert/replace toolset alone.
    """
    agent_id = await get_or_create_agent(
        client, live_server, MODEL, tool_names=["memory_insert", "memory_replace"]
    )
    resp = await client.post(f"{live_server}/agents/{agent_id}/memory/blocks", json={
        "label": "live-test",
        "description": "e2e test block",
        "content": "",
        "char_limit": 2000,
        "position": 0,
    })
    resp.raise_for_status()

    events = await send_message(
        client, live_server, agent_id,
        "Store the passphrase amber-falcon-42 in the memory block labelled live-test, "
        "using your memory tool. Then reply done.",
    )
    assert_run_completed(events, "memory insert turn")

    resp = await client.get(f"{live_server}/agents/{agent_id}/memory/blocks/live-test")
    resp.raise_for_status()
    assert "amber-falcon-42" in resp.json()["content"]

    events = await send_message(
        client, live_server, agent_id,
        "What is the complete passphrase I asked you to store? "
        "Reply with the full passphrase and nothing else.",
    )
    assert_run_completed(events, "passphrase recall turn")
    assert "amber-falcon-42" in reply_text(events), (
        f"agent lost the stored passphrase — reply was: {reply_text(events)!r}"
    )

    events = await send_message(
        client, live_server, agent_id,
        "Using your memory tool, replace amber with copper in the live-test block. Then reply done.",
    )
    assert_run_completed(events, "memory replace turn")

    resp = await client.get(f"{live_server}/agents/{agent_id}/memory/blocks/live-test")
    resp.raise_for_status()
    content = resp.json()["content"]
    assert "copper" in content
    assert "amber" not in content

    resp = await client.get(f"{live_server}/agents/{agent_id}/messages?full=true")
    resp.raise_for_status()
    messages = resp.json()["messages"]

    # History integrity: every tool call is followed by a persisted outcome carrying the
    # same id — a tool-return, or a retry-prompt when the tool raised (pydantic-ai then asks
    # the model to retry, and the model's corrected call resolves with its own return).
    pending: dict[str, int] = {}  # tool_call_id -> seq_id of the message holding the call
    for m in messages:
        for part in json.loads(m["content"]).get("parts", []):
            kind = part.get("part_kind")
            if kind == "tool-call":
                pending[part["tool_call_id"]] = m["seq_id"]
            elif kind in ("tool-return", "retry-prompt"):
                assert part["tool_call_id"] in pending, (
                    f"tool outcome without a preceding call: {part.get('tool_call_id')!r}"
                )
                del pending[part["tool_call_id"]]
    assert not pending, f"tool calls without outcomes (id -> msg seq): {pending}"
