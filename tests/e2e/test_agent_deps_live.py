"""E2E tests for AgentDeps behavior against a live server.

Exercises, through the API only: chat history persistence, system-instruction changes
reaching the compiled prompt of real runs, and memory tools writing and reading through
the model with an intact message history. Requires an OPENROUTER_API_KEY (via .env or
exported env).

Run with: pytest tests/e2e -m e2e
"""
import json

import httpx

from tests.e2e.conftest import (
    TEST_AGENT_INSTRUCTIONS,
    assert_run_completed,
    get_or_create_agent,
    reply_text,
    send_message,
)

MODEL = "openrouter:z-ai/glm-5.3-flash"

CODEWORD_ONE = "marlin-echo-9"
CODEWORD_TWO = "kestrel-vale-4"


async def test_chat_history_and_instruction_changes(live_server: str, client: httpx.AsyncClient):
    """Chat turns persist in order, and changed instructions reach the compiled prompt of real
    runs."""
    agent_id = await get_or_create_agent(
        client, live_server, MODEL,
        system_instructions=(
            f"{TEST_AGENT_INSTRUCTIONS}\n"
            f"If the user asks for the codeword, reply with exactly: {CODEWORD_ONE}"
        ),
    )

    async def ask_for_codeword(expected: str, when: str) -> None:
        """Ask the codeword question and assert the reply carries the expected codeword."""
        events = await send_message(client, live_server, agent_id, "What is the codeword?")
        assert_run_completed(events, f"codeword turn {when}")
        reply = reply_text(events)
        assert expected in reply, f"{when}: expected {expected!r} in reply — got {reply!r}"

    await ask_for_codeword(CODEWORD_ONE, "before the instructions change")

    resp = await client.put(
        f"{live_server}/agents/{agent_id}/system-instructions",
        json={
            "system_instructions": (
                f"{TEST_AGENT_INSTRUCTIONS}\n"
                f"If the user asks for the codeword, reply with exactly: {CODEWORD_TWO}"
            )
        },
    )
    resp.raise_for_status()

    await ask_for_codeword(CODEWORD_TWO, "after the instructions change")

    resp = await client.get(f"{live_server}/agents/{agent_id}/messages?full=true")
    resp.raise_for_status()
    messages = resp.json()["messages"]
    assert len(messages) == 4, f"expected 4 messages, got {len(messages)}: {messages}"
    assert [m["seq_id"] for m in messages] == [0, 1, 2, 3]
    assert [m["type"] for m in messages] == [
        "ModelRequest", "ModelResponse", "ModelRequest", "ModelResponse",
    ]


async def test_memory_tools_write_and_read(live_server: str, client: httpx.AsyncClient):
    """The model writes through memory tools, and every tool call is answered in the history.

    The block is pre-created via the API: memory_insert can only write into an EXISTING
    block (block creation is not exposed as a tool), so the model cannot fulfil "store in
    a new block" with the insert/replace toolset alone.
    """
    label = "live-test"
    passphrase = "amber-falcon-42"
    old_word, _, _ = passphrase.partition("-")  # "amber" — what the replace prompt targets
    new_word = "copper"

    agent_id = await get_or_create_agent(
        client, live_server, MODEL, tool_names=["memory_insert", "memory_replace"]
    )
    resp = await client.post(f"{live_server}/agents/{agent_id}/memory/blocks", json={
        "label": label,
        "description": "e2e test block",
        "content": "",
        "char_limit": 2000,
        "position": 0,
    })
    resp.raise_for_status()

    events = await send_message(
        client, live_server, agent_id,
        f"Store the passphrase {passphrase} in the memory block labelled {label}, "
        "using your memory tool. Then reply done.",
    )
    assert_run_completed(events, "memory insert turn")

    resp = await client.get(f"{live_server}/agents/{agent_id}/memory/blocks/{label}")
    resp.raise_for_status()
    assert passphrase in resp.json()["content"]

    events = await send_message(
        client, live_server, agent_id,
        "What passphrase did I ask you to store? Answer with only the passphrase.",
    )
    assert_run_completed(events, "passphrase recall turn")
    assert passphrase in reply_text(events), (
        f"agent lost the stored passphrase — reply was: {reply_text(events)!r}"
    )

    events = await send_message(
        client, live_server, agent_id,
        "Using your memory tool, replace amber with copper in the live-test block. "
        "Then reply done.",
    )
    assert_run_completed(events, "memory replace turn")

    resp = await client.get(f"{live_server}/agents/{agent_id}/memory/blocks/live-test")
    resp.raise_for_status()
    content = resp.json()["content"]
    assert new_word in content
    assert old_word not in content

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
