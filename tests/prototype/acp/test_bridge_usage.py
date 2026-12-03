"""Tests for usage_update in acp.bridge.

The bridge fills Nori's context meter from Agent Home's /agents/status: used =
the agent's total tokens as of its latest model response, size = its soft
compaction limit.

No HITL review
"""

from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from prototype.acp.bridge import BridgeState, send_usage_update


AGENT_ID = "test-agent-id"
SERVER_URL = "http://agent-home.test"
SESSION_ID = AGENT_ID


def _status_client(rows: Any) -> AsyncMock:
    client = AsyncMock(spec=httpx.AsyncClient)
    request = httpx.Request("GET", f"{SERVER_URL}/agents/status")
    client.get.return_value = httpx.Response(200, json=rows, request=request)
    return client


def _row(**overrides: Any) -> dict[str, Any]:
    row = {
        "id": AGENT_ID,
        "name": "Opus",
        "total_tokens": 42000,
        "soft_compaction_limit": 100000,
        "stale": False,
        "active": False,
    }
    row.update(overrides)
    return row


@pytest.fixture
def state() -> BridgeState:
    return BridgeState(server_url=SERVER_URL, agent_id=AGENT_ID)


@pytest.mark.asyncio
async def test_sends_the_agents_context_against_its_soft_limit(state: BridgeState):
    client = _status_client([_row(id="other-agent", total_tokens=7), _row()])

    with patch("prototype.acp.bridge.send") as mock_send:
        await send_usage_update(state, SESSION_ID, client)

    assert mock_send.call_args[0][0]["params"] == {
        "sessionId": SESSION_ID,
        "update": {"sessionUpdate": "usage_update", "used": 42000, "size": 100000},
    }
    client.get.assert_awaited_once_with(f"{SERVER_URL}/agents/status")


@pytest.mark.asyncio
@pytest.mark.parametrize("row", [_row(total_tokens=None), _row(stale=True)])
async def test_sends_nothing_without_a_current_measurement(state: BridgeState, row: dict[str, Any]):
    with patch("prototype.acp.bridge.send") as mock_send:
        await send_usage_update(state, SESSION_ID, _status_client([row]))

    mock_send.assert_not_called()


@pytest.mark.asyncio
async def test_sends_nothing_when_the_agent_is_not_listed(state: BridgeState):
    with patch("prototype.acp.bridge.send") as mock_send:
        await send_usage_update(state, SESSION_ID, _status_client([_row(id="other-agent")]))

    mock_send.assert_not_called()


@pytest.mark.asyncio
async def test_a_status_failure_is_not_fatal(state: BridgeState):
    client = AsyncMock(spec=httpx.AsyncClient)
    client.get.side_effect = httpx.ConnectError("down")

    with patch("prototype.acp.bridge.send") as mock_send:
        await send_usage_update(state, SESSION_ID, client)

    mock_send.assert_not_called()
