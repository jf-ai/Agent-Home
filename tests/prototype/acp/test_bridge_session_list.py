"""Tests for session/list in acp.bridge.

Nori lists the agent's sessions at startup and for /resume. The bridge answers
with its one session, marked `nori/resumeOnStart` so Nori loads it at startup.

No HITL review
"""

from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from prototype.acp.bridge import BridgeState, handle_initialize, handle_session_list


AGENT_ID = "test-agent-id"
SERVER_URL = "http://agent-home.test"


def _client(get: Any) -> AsyncMock:
    """An httpx client whose GET answers with `get` (a response or an exception)."""
    client = AsyncMock(spec=httpx.AsyncClient)
    client.get.side_effect = [get]
    return client


def _agent_response(body: dict[str, Any]) -> httpx.Response:
    request = httpx.Request("GET", f"{SERVER_URL}/agents/{AGENT_ID}")
    return httpx.Response(200, json=body, request=request)


@pytest.fixture
def state() -> BridgeState:
    return BridgeState(server_url=SERVER_URL, agent_id=AGENT_ID)


@pytest.mark.asyncio
async def test_initialize_advertises_session_list(state: BridgeState):
    with patch("prototype.acp.bridge.send") as mock_send:
        await handle_initialize(state, {"id": 1, "method": "initialize"})

    capabilities = mock_send.call_args[0][0]["result"]["agentCapabilities"]
    assert capabilities["loadSession"] is True
    assert capabilities["sessionCapabilities"] == {"list": {}}


@pytest.mark.asyncio
async def test_session_list_returns_the_agent_session_marked_resume_on_start(
    state: BridgeState,
):
    client = _client(_agent_response({"id": AGENT_ID, "name": "Opus"}))
    msg = {"id": 2, "method": "session/list", "params": {"cwd": "/home/user/project"}}

    with patch("prototype.acp.bridge.send") as mock_send:
        await handle_session_list(state, msg, client)

    assert mock_send.call_args[0][0] == {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {
            "sessions": [
                {
                    "sessionId": AGENT_ID,
                    "cwd": "/home/user/project",
                    "_meta": {"nori/resumeOnStart": True},
                    "title": "Opus",
                }
            ]
        },
    }
    client.get.assert_awaited_once_with(f"{SERVER_URL}/agents/{AGENT_ID}")


@pytest.mark.asyncio
async def test_session_list_without_cwd_uses_the_bridge_cwd(state: BridgeState):
    client = _client(_agent_response({"id": AGENT_ID, "name": "Opus"}))

    with (
        patch("prototype.acp.bridge.send") as mock_send,
        patch("prototype.acp.bridge.os.getcwd", return_value="/bridge/cwd"),
    ):
        await handle_session_list(state, {"id": 3, "method": "session/list"}, client)

    session = mock_send.call_args[0][0]["result"]["sessions"][0]
    assert session["cwd"] == "/bridge/cwd"


@pytest.mark.asyncio
async def test_session_list_still_answers_when_the_agent_name_is_unavailable(
    state: BridgeState,
):
    client = _client(httpx.ConnectError("server down"))
    msg = {"id": 4, "method": "session/list", "params": {"cwd": "/p"}}

    with patch("prototype.acp.bridge.send") as mock_send:
        await handle_session_list(state, msg, client)

    assert mock_send.call_args[0][0]["result"]["sessions"] == [
        {
            "sessionId": AGENT_ID,
            "cwd": "/p",
            "_meta": {"nori/resumeOnStart": True},
        }
    ]


@pytest.mark.asyncio
async def test_session_list_without_agent_id_is_an_error():
    client = _client(_agent_response({}))
    msg = {"id": 5, "method": "session/list", "params": {"cwd": "/p"}}

    with patch("prototype.acp.bridge.send") as mock_send:
        await handle_session_list(BridgeState(), msg, client)

    assert mock_send.call_args[0][0]["error"]["code"] == -32000
    client.get.assert_not_awaited()
