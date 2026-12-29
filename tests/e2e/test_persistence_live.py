"""E2E tests of persistence behavior against a live server.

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
    turn_events: list[dict] = []  # all turns' SSE events — the history spans every turn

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
    turn_events.extend(events)
    assert_run_completed(events, "memory insert turn")

    resp = await client.get(f"{live_server}/agents/{agent_id}/memory/blocks/{label}")
    resp.raise_for_status()
    assert passphrase in resp.json()["content"]

    events = await send_message(
        client, live_server, agent_id,
        "What passphrase did I ask you to store? Answer with only the passphrase.",
    )
    turn_events.extend(events)
    assert_run_completed(events, "passphrase recall turn")
    assert passphrase in reply_text(events), (
        f"agent lost the stored passphrase — reply was: {reply_text(events)!r}"
    )

    events = await send_message(
        client, live_server, agent_id,
        f"Using your memory tool, replace {old_word} with {new_word} in the {label} block. "
        "Then reply done.",
    )
    turn_events.extend(events)
    assert_run_completed(events, "memory replace turn")

    resp = await client.get(f"{live_server}/agents/{agent_id}/memory/blocks/{label}")
    resp.raise_for_status()
    content = resp.json()["content"]
    assert new_word in content
    assert old_word not in content

    # History guarantee: the stored history holds, in order, the content the stream showed.
    # Rebuild the expected part list from the stream's authoritative boundaries (PartEnd
    # carries the complete part; FunctionToolResultEvent carries the outcome), then compare
    # against the stored rows' parts. Semantic keys only — provider/signature/timestamp
    # fields are serialization detail. Stored user-prompt parts are dropped: they never
    # stream, their content is Agent Home's decorated input.
    def content_parts(part: dict) -> dict:
        return {k: part[k] for k in ("part_kind", "content", "args", "tool_name", "tool_call_id")
                if part.get(k) is not None}

    streamed_parts: list[dict] = []
    for e in turn_events:
        if e["event"] == "PartEndEvent":
            part = e["data"]["part"]
            if part["part_kind"] in ("thinking", "text", "tool-call"):
                streamed_parts.append(content_parts(part))
        elif e["event"] in (
            "FunctionToolResultEvent",
            # Framework records that pydantic-ai persists in the request and
            # streams as standalone events rather than PartEndEvent parts.
            "ModelSettingsDeltaEvent",
            "ToolAvailabilityDeltaEvent",
            "CapabilityLoadDeltaEvent",
        ):
            streamed_parts.append(content_parts(e["data"]["part"]))

    resp = await client.get(f"{live_server}/agents/{agent_id}/messages?full=true")
    resp.raise_for_status()
    messages = resp.json()["messages"]

    stored_parts: list[dict] = []
    for m in messages:
        for part in json.loads(m["content"]).get("parts", []):
            if part.get("part_kind") != "user-prompt":
                stored_parts.append(content_parts(part))

    assert streamed_parts == stored_parts, (
        f"stored history does not match the stream:\n"
        f"streamed: {json.dumps(streamed_parts, indent=1)}\n"
        f"stored:   {json.dumps(stored_parts, indent=1)}"
    )

    # Message boundaries: requests and responses strictly alternate, open and close correctly.
    row_types = [m["type"] for m in messages]
    assert row_types[0] == "ModelRequest" and row_types[-1] == "ModelResponse"
    assert all(a != b for a, b in zip(row_types, row_types[1:])), f"non-alternating rows: {row_types}"
