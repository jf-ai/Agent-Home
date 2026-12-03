"""Tests for real-time SSE stream processing in acp.bridge.

Tests verify that _process_stream_event correctly handles:
- RunStarted: sends status=working to Nori
- RunCompleted: sends status=idle to Nori
- Content events: forwarded via process_sse_event

No HITL review
"""

import json
from unittest.mock import AsyncMock, patch

import pytest

from prototype.acp.bridge import (
    BridgeState,
    StreamState,
    _process_stream_event,
)


SESSION_ID = "test-session-id"


class TestProcessStreamEvent:
    """Tests for _process_stream_event."""

    @pytest.fixture
    def state(self) -> BridgeState:
        """Fresh bridge state for each test."""
        return BridgeState()

    @pytest.fixture
    def stream_state(self) -> StreamState:
        """Fresh stream state for each test."""
        return StreamState()

    @pytest.mark.asyncio
    async def test_run_started_sends_working_status(self, state: BridgeState, stream_state: StreamState):
        """RunStarted event should send status=working to Nori."""
        with patch("prototype.acp.bridge.send") as mock_send:
            await _process_stream_event(
                state, stream_state, SESSION_ID, "RunStartedEvent", "{}"
            )

        assert state.observer_turn_id is not None
        mock_send.assert_called_once()
        call_arg = mock_send.call_args[0][0]
        assert call_arg["params"]["update"]["_meta"] == {
            "nori": {"status": "working"},
            "nori/turnId": state.observer_turn_id,
            "nori/turnState": "active",
        }

    @pytest.mark.asyncio
    async def test_run_started_with_prompt_emits_user_message(self, state: BridgeState, stream_state: StreamState):
        """RunStarted with prompt should send working status then user_message_chunk."""
        with patch("prototype.acp.bridge.send") as mock_send:
            await _process_stream_event(
                state, stream_state, SESSION_ID, "RunStartedEvent", '{"prompt": "Hello from another agent!"}'
            )

        assert state.observer_turn_id is not None
        assert mock_send.call_count == 2
        # First call: status=working
        first_call = mock_send.call_args_list[0][0][0]
        assert first_call["params"]["update"]["_meta"]["nori"]["status"] == "working"
        # Second call: user_message_chunk with prompt
        second_call = mock_send.call_args_list[1][0][0]
        assert second_call["params"]["update"]["sessionUpdate"] == "user_message_chunk"
        assert second_call["params"]["update"]["content"]["text"] == "Hello from another agent!"

    @pytest.mark.asyncio
    async def test_run_started_skipped_if_already_active(self, state: BridgeState, stream_state: StreamState):
        """RunStarted should not double-send status if already in working state."""
        state.observer_turn_id = "first-turn"
        with patch("prototype.acp.bridge.send") as mock_send:
            await _process_stream_event(
                state, stream_state, SESSION_ID, "RunStartedEvent", "{}"
            )

        # Should not send anything since already active and no prompt; the
        # open turn keeps its id
        mock_send.assert_not_called()
        assert state.observer_turn_id == "first-turn"

    @pytest.mark.asyncio
    async def test_run_started_with_prompt_still_emits_if_already_active(self, state: BridgeState, stream_state: StreamState):
        """RunStarted with prompt should still emit user_message_chunk even if already active."""
        state.observer_turn_id = "first-turn"
        with patch("prototype.acp.bridge.send") as mock_send:
            await _process_stream_event(
                state, stream_state, SESSION_ID, "RunStartedEvent", '{"prompt": "Hello!"}'
            )

        # Should emit user_message_chunk but not status (already active)
        mock_send.assert_called_once()
        call_arg = mock_send.call_args[0][0]
        assert call_arg["params"]["update"]["sessionUpdate"] == "user_message_chunk"

    @pytest.mark.asyncio
    async def test_run_completed_sends_idle_status(self, state: BridgeState, stream_state: StreamState):
        """RunCompleted event should send status=idle to Nori."""
        state.observer_turn_id = "turn-1"
        with patch("prototype.acp.bridge.send") as mock_send:
            await _process_stream_event(
                state, stream_state, SESSION_ID, "RunCompletedEvent", '{"status": "success"}'
            )

        assert state.observer_turn_id is None
        mock_send.assert_called_once()
        call_arg = mock_send.call_args[0][0]
        assert call_arg["params"]["update"]["_meta"] == {
            "nori": {"status": "idle"},
            "nori/turnId": "turn-1",
            "nori/turnState": "idle",
        }

    @pytest.mark.asyncio
    async def test_cancelled_run_confirms_the_cancel(self, state: BridgeState, stream_state: StreamState):
        """A run Agent Home reports cancelled ends its turn with stopReason cancelled."""
        state.observer_turn_id = "turn-1"
        with patch("prototype.acp.bridge.send") as mock_send:
            await _process_stream_event(
                state, stream_state, SESSION_ID, "RunCompletedEvent", '{"status": "cancelled"}'
            )

        assert mock_send.call_args[0][0]["params"]["update"]["_meta"] == {
            "nori": {"status": "idle"},
            "nori/turnId": "turn-1",
            "nori/turnState": "idle",
            "nori/stopReason": "cancelled",
        }

    @pytest.mark.asyncio
    async def test_each_run_gets_a_fresh_turn_id(self, state: BridgeState, stream_state: StreamState):
        """Turn ids are per run, so a later idle frame never confirms an earlier turn."""
        ids = []
        with patch("prototype.acp.bridge.send"):
            for _ in range(2):
                await _process_stream_event(state, stream_state, SESSION_ID, "RunStartedEvent", "{}")
                ids.append(state.observer_turn_id)
                await _process_stream_event(
                    state, stream_state, SESSION_ID, "RunCompletedEvent", '{"status": "success"}'
                )

        assert None not in ids
        assert ids[0] != ids[1]

    @pytest.mark.asyncio
    async def test_run_completed_skipped_if_not_active(self, state: BridgeState, stream_state: StreamState):
        """RunCompleted should not send idle if not in working state."""
        state.observer_turn_id = None
        with patch("prototype.acp.bridge.send") as mock_send:
            await _process_stream_event(
                state, stream_state, SESSION_ID, "RunCompletedEvent", '{"status": "success"}'
            )

        # Should not send anything since not active
        mock_send.assert_not_called()

    @pytest.mark.asyncio
    async def test_content_events_forwarded(self, state: BridgeState, stream_state: StreamState):
        """Content events should be forwarded via process_sse_event."""
        with patch("prototype.acp.bridge.process_sse_event", new_callable=AsyncMock) as mock_process:
            await _process_stream_event(
                state, stream_state, SESSION_ID, "PartDeltaEvent",
                '{"delta": {"content_delta": "hello"}}'
            )

        mock_process.assert_called_once()
        # Verify it was called with the right event type
        assert mock_process.call_args[0][3] == "PartDeltaEvent"

    @pytest.mark.asyncio
    async def test_handles_invalid_json_gracefully(self, state: BridgeState, stream_state: StreamState):
        """Invalid JSON should be logged and skipped, not raise."""
        with patch("prototype.acp.bridge.send") as mock_send, \
             patch("prototype.acp.bridge.logger") as mock_logger:
            # Should not raise
            await _process_stream_event(
                state, stream_state, SESSION_ID, "RunStartedEvent", "not valid json {"
            )

        mock_send.assert_not_called()
        mock_logger.warning.assert_called_once()
