"""Tests for session/prompt's stop reason and session/cancel in acp.bridge.

Nori holds its prompt queue after a turn that stopped with "cancelled" and
drains it after "end_turn", so a prompt whose run was cancelled must say so.

No HITL review
"""

from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from prototype.acp.bridge import BridgeState, handle_session_cancel, handle_session_prompt


AGENT_ID = "test-agent-id"
SERVER_URL = "http://agent-home.test"


class _StreamResponse:
    """Stands in for the context manager httpx.AsyncClient.stream returns."""

    status_code = 200

    async def __aenter__(self) -> "_StreamResponse":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None


def _cancel_response(status_code: int) -> httpx.Response:
    request = httpx.Request("POST", f"{SERVER_URL}/agents/{AGENT_ID}/cancel")
    return httpx.Response(status_code, request=request)


@pytest.fixture
def state() -> BridgeState:
    return BridgeState(server_url=SERVER_URL, agent_id=AGENT_ID)


PROMPT = {
    "id": 7,
    "method": "session/prompt",
    "params": {"sessionId": AGENT_ID, "prompt": [{"type": "text", "text": "hi"}]},
}


async def _run_prompt(state: BridgeState, cancel_status: int | None) -> dict[str, Any]:
    """Run a prompt; when cancel_status is set, Nori cancels it mid-stream."""
    client = AsyncMock(spec=httpx.AsyncClient)
    client.stream = lambda *args, **kwargs: _StreamResponse()
    if cancel_status is not None:
        client.post.return_value = _cancel_response(cancel_status)

    async def stream_events(*args: Any) -> dict[str, int]:
        if cancel_status is not None:
            await handle_session_cancel(state, {"method": "session/cancel"}, client)
        return {}

    with (
        patch("prototype.acp.bridge.process_sse_stream", side_effect=stream_events),
        patch("prototype.acp.bridge.send_usage_update"),
        patch("prototype.acp.bridge.send") as mock_send,
    ):
        await handle_session_prompt(state, PROMPT, client)

    return mock_send.call_args[0][0]


@pytest.mark.asyncio
async def test_a_completed_prompt_ends_the_turn(state: BridgeState):
    reply = await _run_prompt(state, cancel_status=None)

    # No usage: Agent Home doesn't report it to the bridge.
    assert reply["result"] == {"sessionId": AGENT_ID, "stopReason": "end_turn"}
    assert state.prompt_active is False


@pytest.mark.asyncio
async def test_a_prompt_cancelled_mid_run_reports_cancelled(state: BridgeState):
    reply = await _run_prompt(state, cancel_status=202)

    assert reply["result"]["stopReason"] == "cancelled"
    assert state.prompt_active is False


@pytest.mark.asyncio
async def test_a_cancel_that_found_no_run_leaves_the_prompt_ending_normally(state: BridgeState):
    reply = await _run_prompt(state, cancel_status=409)

    assert reply["result"]["stopReason"] == "end_turn"


@pytest.mark.asyncio
async def test_the_next_prompt_starts_uncancelled(state: BridgeState):
    await _run_prompt(state, cancel_status=202)

    reply = await _run_prompt(state, cancel_status=None)

    assert reply["result"]["stopReason"] == "end_turn"


@pytest.mark.asyncio
async def test_cancelling_an_agent_owned_turn_does_not_mark_a_prompt(state: BridgeState):
    client = AsyncMock(spec=httpx.AsyncClient)
    client.post.return_value = _cancel_response(202)

    await handle_session_cancel(state, {"method": "session/cancel"}, client)

    assert state.prompt_cancelled is False


class _ErrorStreamResponse(_StreamResponse):
    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        self._body = body

    async def aread(self) -> bytes:
        return self._body


@pytest.mark.asyncio
async def test_a_busy_agent_is_reported_as_busy_not_as_an_auth_error(state: BridgeState):
    client = AsyncMock(spec=httpx.AsyncClient)
    client.stream = lambda *args, **kwargs: _ErrorStreamResponse(423, b'{"detail": "locked"}')

    with patch("prototype.acp.bridge.send") as mock_send:
        await handle_session_prompt(state, PROMPT, client)

    assert mock_send.call_args[0][0]["error"] == {
        "code": -32011,
        "message": "Agent is busy with another turn",
        "data": {"noriErrorCode": "agent_busy", "retryable": True, "detail": '{"detail": "locked"}'},
    }
    assert state.prompt_active is False


@pytest.mark.asyncio
async def test_an_unreachable_server_is_reported_as_unreachable(state: BridgeState):
    client = AsyncMock(spec=httpx.AsyncClient)

    def refuse(*args: Any, **kwargs: Any) -> _StreamResponse:
        raise httpx.ConnectError("connection refused")

    client.stream = refuse

    with patch("prototype.acp.bridge.send") as mock_send:
        await handle_session_prompt(state, PROMPT, client)

    assert mock_send.call_args[0][0]["error"]["code"] == -32010


@pytest.mark.asyncio
async def test_the_usage_update_goes_out_before_the_prompt_response(state: BridgeState):
    """Nori credits context growth to a prompt turn only while it is active."""
    order: list[str] = []
    client = AsyncMock(spec=httpx.AsyncClient)
    client.stream = lambda *args, **kwargs: _StreamResponse()

    async def usage_update(*args: Any) -> None:
        order.append("usage_update")

    with (
        patch("prototype.acp.bridge.process_sse_stream", return_value=None),
        patch("prototype.acp.bridge.send_usage_update", side_effect=usage_update),
        patch("prototype.acp.bridge.send", side_effect=lambda msg: order.append(
            "response" if "result" in msg else "other"
        )),
    ):
        await handle_session_prompt(state, PROMPT, client)

    assert order == ["usage_update", "response"]
