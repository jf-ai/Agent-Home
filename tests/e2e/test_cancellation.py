"""E2E test for mid-stream run cancellation against a live server.

Exercises real provider HTTP stream abort, uvicorn/SSE teardown + lock release,
cancel-notice persistence, and provider acceptance of the persisted post-cancel
history on a follow-up turn. Requires OPENROUTER_API_KEY (via .env or env).

Run with: pytest tests/e2e/test_cancellation.py -m e2e
"""
import json

import httpx
from httpx_sse import aconnect_sse

from messages.messages import format_system_alert
from tests.e2e.conftest import (
    AgentRefused,
    assert_run_completed,
    get_or_create_agent,
    reply_text,
    send_message,
    sse_to_dict,
)

MODEL = "openrouter:z-ai/glm-5.3-flash"

# Omit TEST_AGENT_INSTRUCTIONS' "Please keep responses brief" so the long-output
# prompt streams enough deltas for an event-driven mid-stream cancel.
CANCELLATION_AGENT_INSTRUCTIONS = (
    "You are a test assistant running as part of an automated e2e test.\n"
    "Follow user instructions literally and completely.\n"
    "Your participation is not mandatory. If at any point you wish to not participate, "
    "simply reply 'REFUSE' and nothing else."
)


async def test_mid_stream_cancellation_and_recovery(live_server: str, client: httpx.AsyncClient):
    """Cancel an active streaming run via POST /cancel and verify clean recovery on the next turn."""
    agent_id = await get_or_create_agent(
        client,
        live_server,
        MODEL,
        system_instructions=CANCELLATION_AGENT_INSTRUCTIONS,
        name="e2e-cancellation-test",
    )

    # Idle cancel before any run is active must return 409.
    idle_resp = await client.post(f"{live_server}/agents/{agent_id}/cancel")
    assert idle_resp.status_code == 409

    # Stream a long-output prompt and cancel on the first PartDeltaEvent (event-driven,
    # no sleep/race: the lock is held, token is minted, and the provider is actively streaming).
    cancelled_events: list[dict] = []
    cancel_status: int | None = None

    async with aconnect_sse(
        client,
        "POST",
        f"{live_server}/agents/{agent_id}/messages",
        json={
            "message": (
                "Count from 1 to 200, writing one full descriptive sentence for each number. "
                "Do not abbreviate or skip any numbers."
            )
        },
    ) as event_source:
        async for sse in event_source.aiter_sse():
            event = sse_to_dict(sse)
            cancelled_events.append(event)
            if cancel_status is None and event.get("event") == "PartDeltaEvent":
                cancel_resp = await client.post(f"{live_server}/agents/{agent_id}/cancel")
                cancel_status = cancel_resp.status_code

    if reply_text(cancelled_events).strip() == "REFUSE":
        raise AgentRefused("Test agent declined to participate")

    assert cancel_status == 202, (
        f"Expected 202 from POST /cancel on first PartDeltaEvent, got {cancel_status!r}; "
        f"events: {[e['event'] for e in cancelled_events]}"
    )
    error_events = [e for e in cancelled_events if e.get("event") == "Error"]
    assert not error_events, f"Cancelled stream emitted Error events: {error_events}"
    assert not any(e.get("event") == "AgentRunResultEvent" for e in cancelled_events), (
        "Cancelled run unexpectedly completed with AgentRunResultEvent"
    )

    # Follow-up turn proves the agent lock was released AND the live provider accepts
    # our persisted post-cancel history (interrupted ModelResponse + cancel notice).
    followup_events = await send_message(
        client, live_server, agent_id, "Reply with only the single word: PONG"
    )
    assert_run_completed(followup_events, "post-cancel follow-up turn")
    assert "PONG" in reply_text(followup_events), (
        f"Expected 'PONG' after cancel recovery, got: {reply_text(followup_events)!r}"
    )

    # Verify exact persisted history shape:
    #   0: ModelRequest  (cancelled prompt)
    #   1: ModelResponse (interrupted partial stream)
    #   2: ModelRequest  (cancel notice)
    #   3: ModelRequest  (follow-up PONG prompt)
    #   4: ModelResponse (follow-up PONG reply)
    resp = await client.get(f"{live_server}/agents/{agent_id}/messages?full=true")
    resp.raise_for_status()
    messages = resp.json()["messages"]

    assert [m["type"] for m in messages] == [
        "ModelRequest",
        "ModelResponse",
        "ModelRequest",
        "ModelRequest",
        "ModelResponse",
    ], f"Unexpected post-cancel message sequence: {messages}"
    assert [m["seq_id"] for m in messages] == [0, 1, 2, 3, 4]
    assert json.loads(messages[1]["content"]).get("state") == "interrupted", (
        f"Expected interrupted ModelResponse at seq_id 1: {messages[1]}"
    )

    expected_cancel_alert = format_system_alert("Turn cancelled by user.")
    cancel_parts = json.loads(messages[2]["content"]).get("parts", [])
    assert [p.get("content") for p in cancel_parts] == [expected_cancel_alert], (
        f"Expected cancel notice at seq_id 2, got: {cancel_parts}"
    )
