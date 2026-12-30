"""
Tests for agent runner, our loop on top of the pyantic AI loop (IE what recieves messages and drives the pyd AI loop)

TODO: This is currently inappropriately tangled with the handle_message route test because the implementation itself 
is tangled with the handle_message route. We can improve this if/when we switch to the StatefulAgent pattern

TODO(runner-refactor): pydantic-ai prefetches the model step after ToolResultEvent; when compaction
breaks the run, that response is discarded. The runner refactor and agentic compaction should be able
to eliminate this wasted call. Keep _BaseRouteTest._persist_noop's scheduling yields (they simulate
production DB I/O regardless), but update the prefetch-dependent expectations in
TestRunStatefulAgentCompaction: test_only_interrupts_directly_after_tool_return and
test_resumed_run_persists_new_messages_not_stale. Unchanged assertions would mean the waste remains.
"""

# Standard library
import asyncio
import importlib.metadata
import inspect
import json
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import AsyncMock, Mock, patch
from typing import Any, Literal
from uuid import uuid4

# Third-party
import pytest
from fastapi import FastAPI, HTTPException
from httpx import AsyncClient, Response
from pydantic_ai import Agent, AgentRunResultEvent, CancellationToken, RunContext
from pydantic_ai.messages import (
    INTERRUPTED_TOOL_RETURN_CONTENT,
    SYNTHESIZED_TOOL_RETURN_METADATA_KEY,
    EnqueuedMessagesEvent,
    InstructionPart,
    ToolCallEvent,
    ToolResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai.models.function import AgentInfo, DeltaThinkingPart, DeltaThinkingCalls, DeltaToolCall, DeltaToolCalls, FunctionModel

# Local
from messages.messages import deserialize_messages, format_system_alert, load_messages, persist_messages
from agent.deps import AgentDeps
from agent.runner import AgentRunResources, run_stateful_agent, COMPACTION_RESUME_NOTICE
from agent.timestamping import add_timestamp_prefix
from agent.types import AgentAppState, MCPConnError
from api.fastapi_deps import get_run_resources
from conftest import DBTestBase, make_mock_agent, local_dummy_tool, assert_ModelMessage_list_eq, make_deps
from db.models import AgentRecord, MemoryBlockRecord
from agent.tools import TOOL_REGISTRY

# Stamp assertions compare against add_timestamp_prefix built at assert time —
# freeze the clock so runner-stamp and expected-stamp can't straddle a second.
pytestmark = pytest.mark.usefixtures("frozen_stamp_clock")

_PERSIST_MESSAGES_SIG = inspect.signature(persist_messages)


def _persist_call_args(call) -> dict:
    """Bind an autospec'd persist_messages mock call to the real signature.

    Style-agnostic extraction: works whether the impl passes args positionally or as kwargs.
    """
    return _PERSIST_MESSAGES_SIG.bind(*call.args, **call.kwargs).arguments


# --- Module-level test data ---

TOOL_CALL_PART = ToolCallPart(tool_name="memory_replace", args={"label": "notes"}, tool_call_id="call-1")
TOOL_RETURN_PART = ToolReturnPart(tool_name="memory_replace", content="Updated.", tool_call_id="call-1")

# Common event sequences for reuse across tests
MINIMAL_STREAM = lambda: [AgentRunResultEvent(result=Mock())]
TEXT_STREAM = lambda: [
    PartStartEvent(index=0, part=TextPart(content="Hello")),
    PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=" world")),
    AgentRunResultEvent(result=Mock()),
]
TOOL_STREAM = lambda: [
    FunctionToolCallEvent(part=TOOL_CALL_PART),
    FunctionToolResultEvent(part=TOOL_RETURN_PART),
    AgentRunResultEvent(result=Mock()),
]


# --- Helpers ---

VALID_SSE_PREFIXES = ("data: ", "event: ", "id: ", "retry: ", ":")

async def collect_sse_events(response: Response) -> list[dict]:
    """Parse SSE events from a streaming response.

    Returns a list of dicts with 'event' (SSE event field) and 'data' (parsed JSON):
        {"event": "PartDeltaEvent", "data": {"index": 0, ...}}

    Assumes event: field precedes data: field within each event block (standard SSE order).
    Asserts that every non-empty line is a recognised SSE field — catches
    garbage or malformed content that a silent filter would miss.
    """
    events = []
    current_event_type: str | None = None
    async for line in response.aiter_lines():
        if not line:
            current_event_type = None  # blank line = event separator
            continue
        assert any(line.startswith(prefix) for prefix in VALID_SSE_PREFIXES), (
            f"Unexpected content in SSE stream: {line!r}"
        )
        if line.startswith("event: "):
            current_event_type = line[7:]
        elif line.startswith("data: "):
            events.append({"event": current_event_type, "data": json.loads(line[6:])})
    return events


DEFAULT_USER_MESSAGE = "You're not a real LLM are you?"
async def stream_and_collect(
    client: AsyncClient,
    agent_id,
    message: str = DEFAULT_USER_MESSAGE,
    headers: dict | None = None,
) -> list[dict]:
    """POST to messages endpoint, assert 200, return parsed SSE events.
    Reduces boilerplate in streaming tests.
    """
    async with client.stream(
        "POST",
        f"/agents/{agent_id}/messages",
        json={"message": message},
        headers=headers or {},
    ) as response:
        assert response.status_code == 200
        return await collect_sse_events(response)


# --- Test Classes ---

class _BaseRouteTest:
    """Base class for test classes that need the standard route-level patches.

    Patches load_messages, deserialize_messages, is_compaction_needed, and compact,
    exposing them as self.mock_load_messages, self.mock_deserialize_msgs,
    self.mock_needs_compact, and self.mock_compact.
    """

    @pytest.fixture(autouse=True)
    def _base_route_patches(self):
        """
        Patch agent runner side effects
        TODO: Consider autospec across the board. Currently only applied to persist_messages
        Came in from refactor where the signature matching for it was explicitly considered.
        """
        with (
            patch("agent.runner.load_messages", new_callable=AsyncMock) as mock_load,
            patch("agent.runner.deserialize_messages") as mock_deserialize,
            patch("agent.runner.is_compaction_needed") as mock_needs_compact,
            patch("agent.runner.compact", new_callable=AsyncMock) as mock_compact,
            patch("agent.runner.persist_messages", autospec=True) as mock_persist_messages,
        ):
            mock_load.return_value = []
            mock_deserialize.return_value = []
            mock_needs_compact.return_value = False

            async def _persist_noop(*args, **kwargs):
                # Production persist does real DB I/O, yielding to the event loop many
                # times. That scheduling window is what lets pydantic-ai's prefetch fire the
                # (wasteful) post-ToolResultEvent model call before the runner can break for
                # compaction — compaction-resume tests assert that call happens. An instantly-
                # returning mock collapses the window; these yields restore production
                # interleaving (the prefetch involves chained tasks — pydantic-ai 2.85 needs >10 ticks).
                for _ in range(30):
                    await asyncio.sleep(0)
                return None  # no token data by default

            mock_persist_messages.side_effect = _persist_noop
            self.mock_load_messages = mock_load
            self.mock_deserialize_msgs = mock_deserialize
            self.mock_needs_compact = mock_needs_compact
            self.mock_compact = mock_compact
            self.mock_persist_messages = mock_persist_messages
            yield


class TestHandleMessage(_BaseRouteTest):
    """
    POST /agents/{agent_id}/messages — main streaming endpoint.
    TODO (Low priority): This test class got a bit confusing, consider simplifying if possible
    """

    @pytest.fixture(autouse=True)
    def mock_agent_dep(self, app: FastAPI, agent_record: AgentRecord, test_engine):
        """Provides self.agent_record, self.test_engine, and self.configure_mock_get_run_resources.

        A MINIMAL_STREAM() default is installed automatically. Tests that need specific events,
        exceptions, or mid-stream failures call self.configure_mock_get_run_resources() to override.
        TODO: Test gap, we don't actually test that the pydantic AI agent is constructed for the loop with the expected inputs
        IE we could not pass the right deps, pass the wrong message history, etc. Pretty sure we also don't check that the right
        method is called on the agent. We already have a mock agent so we can just use that.
        TODO: This is a cleanup for when we refactor this test suite, its disjointed with how we mock the agent in persistence
        and cancellation tests. Can we just use the FunctionModelTestAgent for everything?
        """
        self.agent_record = agent_record
        self.test_engine = test_engine
        agent_app_state = AgentAppState()
        app.state.agent_app_state_reg[agent_record.id] = agent_app_state

        def _configure(events=None, raise_exc=None, raises_mid_stream=None):
            async def _mock_dep():
                if raise_exc is not None:
                    raise raise_exc
                async with agent_app_state.lock:
                    token = CancellationToken()
                    agent_app_state.cancellation_token = token
                    try:
                        yield AgentRunResources(
                            agent=make_mock_agent(events, raises_mid_stream),
                            deps=make_deps(test_engine, agent_record),
                            cancellation_token=token,
                        )
                    finally:
                        agent_app_state.cancellation_token = None

            app.dependency_overrides[get_run_resources] = _mock_dep

        self.configure_mock_get_run_resources = _configure

        # Default: most tests just need a minimal valid stream. Tests that require specific
        # events, exceptions, or mid-stream failures call configure again to override.
        _configure(events=MINIMAL_STREAM())
        yield

        app.dependency_overrides.pop(get_run_resources)
        del app.state.agent_app_state_reg[agent_record.id]

    @pytest.mark.parametrize("events_factory,expected_types", [
        pytest.param(TEXT_STREAM, ["PartStartEvent", "PartDeltaEvent", "AgentRunResultEvent"], id="text-stream"),
        pytest.param(TOOL_STREAM, ["FunctionToolCallEvent", "FunctionToolResultEvent", "AgentRunResultEvent"], id="tool-stream"),
    ])
    async def test_event_types_are_forwarded_as_sse(
        self, client: AsyncClient, events_factory, expected_types
    ):
        """All run_stream_events event types are serialized and forwarded as SSE.

        Covers both text and tool-call streams to verify forwarding is event-agnostic.
        Tool-only stream also confirms zero-text-output runs complete normally.
        """
        self.configure_mock_get_run_resources(events=events_factory())
        sse_events = await stream_and_collect(client, self.agent_record.id)
        assert [e["event"] for e in sse_events] == expected_types

    @pytest.mark.parametrize("exc,expected_status", [
        (HTTPException(status_code=404, detail="not found"), 404),
        (HTTPException(status_code=503, detail="in use"), 503),
    ])
    async def test_dep_http_exception_returns_appropriate_status(
        self, client: AsyncClient, exc, expected_status
    ):
        """HTTPExceptions raised by get_agent_and_deps propagate to the correct HTTP status.

        The actual domain→HTTP translation (AgentNotFoundError→404 etc.) is tested in test_deps.py.
        This test confirms the route correctly surfaces HTTPException from the dependency.
        (This test is somewhat redendant with the one in test_deps, but confirms we're using the dependency as expected)
        """
        self.configure_mock_get_run_resources(raise_exc=exc)
        response = await client.post(f"/agents/{uuid4()}/messages", json={"message": "hi"})
        assert response.status_code == expected_status
    
    async def test_content_type_is_event_stream(self, client: AsyncClient):
        """Response Content-Type is text/event-stream for SSE."""
        async with client.stream(
            "POST",
            f"/agents/{self.agent_record.id}/messages",
            json={"message": "test"},
        ) as response:
            assert "text/event-stream" in response.headers["content-type"]
            await collect_sse_events(response)  # Consume to avoid warnings

    @pytest.fixture
    def broadcast_tracker(self, app: FastAPI):
        """Wraps hub.broadcast to track calls while preserving original behavior."""
        hub = app.state.broadcast_hub
        original_broadcast = hub.broadcast
        calls = []
        def tracking_broadcast(agent_id, event):
            calls.append((agent_id, event))
            original_broadcast(agent_id, event)
        hub.broadcast = tracking_broadcast
        return calls

    async def test_suppress_broadcast_header_skips_broadcast(
        self, client: AsyncClient, broadcast_tracker: list
    ):
        """Suppress-Broadcast header prevents broadcasting to hub."""
        await stream_and_collect(
            client, self.agent_record.id,
            headers={"Suppress-Broadcast": "true"}
        )
        assert broadcast_tracker == []

    async def test_broadcast_occurs_without_suppress_header(
        self, client: AsyncClient, broadcast_tracker: list
    ):
        """Without Suppress-Broadcast header, events are broadcast to hub."""
        await stream_and_collect(client, self.agent_record.id)
        # Should have at least RunStartedEvent and RunCompletedEvent
        assert len(broadcast_tracker) >= 2

    async def test_returns_400_for_malformed_body(self, client: AsyncClient):
        """Missing required 'message' field returns 400 or 422.

        The factory mock is required because FastAPI resolves dependencies before body
        validation — the stub get_agent_factory would otherwise raise NotImplementedError
        and mask the validation error.
        """
        self.configure_mock_get_run_resources(events=[])
        response = await client.post(f"/agents/{uuid4()}/messages", json={})
        assert response.status_code in (400, 422)

    @pytest.mark.parametrize("needs_compact,expect_compact", [(True, True), (False, False)])
    async def test_compaction_called_based_on_check(
        self, client: AsyncClient, needs_compact, expect_compact
    ):
        """compact is called iff is_compaction_needed returns True."""
        self.mock_needs_compact.return_value = needs_compact

        await stream_and_collect(client, self.agent_record.id)

        assert self.mock_compact.called == expect_compact

    async def test_yields_error_event_on_exception(self, client: AsyncClient):
        """Exception mid-stream yields Error SSE event after partial output, then closes."""
        # Simulate partial stream before exception (more realistic than immediate failure)
        self.configure_mock_get_run_resources(
            events=[PartStartEvent(index=0, part=TextPart(content="Starting..."))],
            raises_mid_stream=RuntimeError("something went wrong"),
        )

        sse_events = await stream_and_collect(client, self.agent_record.id)

        # Should see partial event(s) + Error
        assert len(sse_events) == 2
        assert sse_events[0]["event"] == "PartStartEvent"
        assert sse_events[1]["event"] == "Error"
        assert sse_events[1]["data"]["message"] == "\n\nUnexpected internal server error: 'RuntimeError: something went wrong'"

    async def test_slash_command_recompile_returns_result_sse_and_skips_agent(self, client: AsyncClient):
        """/recompile bypasses the agent run entirely and returns a single SlashCommandResult SSE."""
        with patch("prototype.api.slash_commands.compile_system_prompt", new_callable=AsyncMock):
            events = await stream_and_collect(client, self.agent_record.id, message="/recompile")

        assert len(events) == 1
        assert events[0]["event"] == "SlashCommandResult"
        assert events[0]["data"]["name"] == "user_recompile"
        assert events[0]["data"]["status"] == "success"


# ---------------------------------------------------------------------------
# Detailed Persistence test and Cancellation tests
# ---------------------------------------------------------------------------

class FunctionModelTestAgent:
    """Test agent backed by FunctionModel for precise behavioral control.

    Centralises agent construction, message-history capture (self.calls), and
    dependency injection.  Behavior is declared as a sequence of steps consumed
    in order, one per _stream invocation (i.e. one per model call).  Each step
    is either a value to yield or an Exception to raise immediately.

    Class-level constants cover the common scenarios:

        DEFAULT_STEPS  — happy path: tool call → completion text
        CRASH_STEPS    — exception after tool return (no text emitted before crash)

    Usage:
        # Happy path (default)
        agent = FunctionModelTestAgent()

        # Exception after tool return — call before making the request
        agent.set_steps(FunctionModelTestAgent.CRASH_STEPS)

        # Blocking tool (for cancellation/timing tests)
        agent.block_in_tool = True
        # Then in test: await agent.tool_entered.wait(), do assertions,
        # agent.resume_tool_exec.set()

        # Inject into app
        with agent.override_run_resources_factory(app, agent_record, test_engine):
            ...
    TODO(Low priority): The blocking/resuming exectuion in stream/tool is a little duplicatey and could be
    cleaned up a bit with some common infrastructure and helpers to make it easier on callers

    TODO: Is it possible to use pydantic_ai.models.test.TestModel for some of this?
    """

    
    # --- Dummy tool identity ---
    # Couples the FunctionModel stream deltas, expected message parts, and the tool implementation.
    # NOTE: the tool function name below in _build() must match DUMMY_TOOL_NAME.
    ENQUEUED_WARNING_TEXT = "system warning: approaching compaction"

    DUMMY_TOOL_NAME    = "dummy_tool"
    DUMMY_TOOL_ARGS    = '{"arg": "dummy"}'
    DUMMY_TOOL_CALL_ID = "tc-a1"
    TOOL_RETURN_VALUE  = "dummy_tool_return"

    DUMMY_TOOL_CALL_PART  = ToolCallPart(tool_name=DUMMY_TOOL_NAME, args=DUMMY_TOOL_ARGS, tool_call_id=DUMMY_TOOL_CALL_ID)
    DUMMY_TOOL_RETURN_PART = ToolReturnPart(tool_name=DUMMY_TOOL_NAME, content=TOOL_RETURN_VALUE, tool_call_id=DUMMY_TOOL_CALL_ID)

    # --- Step constants (one value or exception per model invocation) ---
    # https://pydantic.dev/docs/ai/api/models/function/#pydantic_ai.models.function.StreamFunctionDef claims we're being bad here, but can't *really* tell why its an issue
    # Its possible its just the Delta index collision we ran into below. Either way, the illict behavior is useful so we keep it for now
    # The different types (raw text, Deltas, etc) is just an artifact of what pydantic AI expects from FunctionModel
    THINKING_TEXT   = "If I think hard enough I will unravel the mysteries of the universe"
    THINKING_STEP   = DeltaThinkingCalls({0: DeltaThinkingPart(content=THINKING_TEXT)})
    PRE_TOOL_TEXT   = "I'll look that up for you."
    TOOL_CALL       = DeltaToolCalls({1: DeltaToolCall(name=DUMMY_TOOL_NAME, json_args=DUMMY_TOOL_ARGS, tool_call_id=DUMMY_TOOL_CALL_ID)})
    COMPLETION_TEXT = "Turn complete."
    CRASH           = RuntimeError("Simulated crash mid-stream")

    # --- Step sequences and expected model messages ---
    # Each entry in the list results in one AsyncIterator. Lists are yielded during a single iterator, single items will be the only item in the iterator
    DEFAULT_STEPS = [[THINKING_STEP, PRE_TOOL_TEXT, TOOL_CALL], COMPLETION_TEXT]
    # DEFAULT_STEPS is what the *model* outputs. Below is what the *agent* outputs, IE what is returned by run_stream_events or similar
    # Not raw chunks but the complete model messages (so what should be persisted, not necessarily what is streamed)
    DEFAULT_EXPECTED_TOTAL_MODELMSGS: list[ModelMessage] = [
        ModelResponse(parts=[ThinkingPart(content=THINKING_TEXT), TextPart(content=PRE_TOOL_TEXT), DUMMY_TOOL_CALL_PART]),
        ModelRequest(parts=[DUMMY_TOOL_RETURN_PART]),
        ModelResponse(parts=[TextPart(content=COMPLETION_TEXT)]),
    ]

    CRASH_STEPS           = [TOOL_CALL, TOOL_CALL, CRASH, COMPLETION_TEXT]  # Two tool calls before crash; completion text should NOT be reached
    THREE_TOOL_CALL_STEPS = [TOOL_CALL, TOOL_CALL, TOOL_CALL, COMPLETION_TEXT]

    # A single tool call/return pair — shared by CRASH_EXPECTED_PARTIAL_MODELMSGS and THREE_TOOL_CALL_EXPECTED_MSGS
    EXPECTED_TOOL_PAIR: list[ModelMessage] = [
        ModelResponse(parts=[DUMMY_TOOL_CALL_PART]),
        ModelRequest(parts=[DUMMY_TOOL_RETURN_PART]),
    ]
    # What should be persisted for CRASH_STEPS: both tool pairs.
    # ToolResultEvent fires after each tool completes, before the next step starts.
    # Our route persists the tool pair atomically on ToolResultEvent, so both pairs
    # are committed before the crash hits on step 3.
    CRASH_EXPECTED_PARTIAL_MODELMSGS: list[ModelMessage] = EXPECTED_TOOL_PAIR * 2
    # THREE_TOOL_CALL_STEPS: 3 tool call/return pairs followed by a final text response
    THREE_TOOL_CALL_EXPECTED_MSGS: list[ModelMessage] = EXPECTED_TOOL_PAIR * 3 + [
        ModelResponse(parts=[TextPart(content=COMPLETION_TEXT)]),
    ]

    def __init__(self) -> None:
        self.calls: list[list] = []
        self.call_infos: list[AgentInfo] = []
        self._stream_step_index = 0
        self._stream_steps = self.DEFAULT_STEPS
        # use to pause tool execution to test intermediate states
        self.block_in_tool = False
        # when True, dummy_tool calls ctx.enqueue() to inject a mid-turn UserPromptPart
        self.enqueue_from_tool = False
        # Set when dummy_tool begins executing (tests can await this); cleared after each resume
        self.tool_entered = asyncio.Event()
        # Tests set this to let dummy_tool resume after blocking
        self.resume_tool_exec = asyncio.Event()
        # use to pause stream emission to test mid-stream cancel timing
        self.block_in_stream = False
        # Set after each chunk is yielded; tests await this, then clear before resuming
        self.chunk_emitted = asyncio.Event()
        # Tests set this to let _stream yield the next chunk
        self.resume_stream = asyncio.Event()
        self._agent = self._build()

    def set_steps(self, steps) -> None:
        """Replace the step sequence and reset the index (call before making a request)."""
        self._stream_steps = steps
        self._stream_step_index = 0

    def reset_for_new_run(self) -> None:
        """Reset state for a subsequent run. Call between multi-run tests."""
        self._stream_step_index = 0
        self.tool_entered.clear()
        self.resume_tool_exec.clear()
        self.chunk_emitted.clear()
        self.resume_stream.clear()

    @property
    def agent(self) -> Agent:
        return self._agent

    @contextmanager
    def override_run_resources_factory(self, app: FastAPI, agent_record, test_engine):
        """
        Install this agent in app's dep overrides; restore previous override on exit.

        Also creates an AgentAppState and injects it into app.state.agent_app_state_reg,
        and acquires the lock for the dep lifetime — mirroring what AgentFactory does.

        If we need to emulate more of the actual thing we're overriding than this,
        we should just make the override use a real factory with a FunctionModelAgent model or something.
        """
        agent_app_state = AgentAppState()
        agent_id = agent_record.id  # capture eagerly — write_scope falls back to expiring record attrs if its rollback/refresh fails
        app.state.agent_app_state_reg[agent_id] = agent_app_state

        async def _make_run_resources():
            async with agent_app_state.lock:
                token = CancellationToken()
                agent_app_state.cancellation_token = token
                try:
                    yield AgentRunResources(
                        agent=self._agent,
                        deps=make_deps(test_engine, agent_record),
                        cancellation_token=token,
                    )
                finally:
                    agent_app_state.cancellation_token = None

        app.dependency_overrides[get_run_resources] = _make_run_resources
        try:
            yield
        finally:
            app.dependency_overrides.pop(get_run_resources)
            del app.state.agent_app_state_reg[agent_id]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build(self) -> Agent[Any, str]:
        # Any (not object) for deps: subclasses narrow it to their own deps type, and
        # object would make those overrides incompatible.
        agent: Agent[Any, str] = Agent(FunctionModel(stream_function=self._stream))

        async def dummy_tool(ctx: RunContext, arg: str) -> str:
            if self.enqueue_from_tool:
                # Pass a complete ModelRequest so pydantic-ai >=2.85 appends a separate
                # adjacent ModelRequest (matching CompactionWarner.after_model_request) rather
                # than splicing a bare part into the tool-return ModelRequest in place.
                ctx.enqueue(ModelRequest(parts=[UserPromptPart(content=self.ENQUEUED_WARNING_TEXT)]))
            if self.block_in_tool:
                self.tool_entered.set()
                await self.resume_tool_exec.wait()

                # Reset incase we have subsequent calls
                self.tool_entered.clear()
                self.resume_tool_exec.clear()
            return self.TOOL_RETURN_VALUE

        agent.tool(dummy_tool)
        return agent

    async def _block_after_chunk(self) -> None:
        """
        Signal that a chunk was emitted and pause until the test resumes us.
        clearing of chunk_emitted is going to be redundant under most uses as caller needs to clear it
        before waiting on it again to avoid immediately unblocking from a stale set.
        """
        self.chunk_emitted.set()
        await self.resume_stream.wait()
        self.resume_stream.clear()
        self.chunk_emitted.clear()

    async def _stream(self, messages, info: AgentInfo):
        """
        Allows for multi-step single streams with setting _stream_steps to contain a list.
        Behavior is: Stream events in a list in _stream_step_index as if they were one model invocation, then on next call move on to next item in _stream_step_index
        This allows us to simulate model behavior across multiple invocations
        """
        self.calls.append(list(messages))
        self.call_infos.append(info)
        step = self._stream_steps[self._stream_step_index]
        self._stream_step_index += 1
        if isinstance(step, Exception):
            raise step
        if isinstance(step, list):
            for chunk in step:
                yield chunk
                if self.block_in_stream:
                    await self._block_after_chunk()
        else:
            yield step
            if self.block_in_stream:
                await self._block_after_chunk()


class _PersistenceAndCancellationTestBase(_BaseRouteTest):
    """Base for test classes that drive a real pydantic-ai Agent.

    Shared assertion and extraction helpers as static methods.
    """

    @pytest.fixture(autouse=True)
    def real_agent_dep(self, app, agent_record, test_engine):
        """Construct a FunctionModelTestAgent and install it via get_run_resources override.

        Exposes self.agent_record and self.function_agent.
        """
        self.agent_record = agent_record
        self.function_agent = FunctionModelTestAgent()
        with self.function_agent.override_run_resources_factory(app, agent_record, test_engine):
            yield

    @staticmethod
    def _list_persisted_messages(mock_persist_messages) -> list:
        """Concatenate messages from all persist_messages calls, in call order."""
        messages = []
        for call in mock_persist_messages.call_args_list:
            messages.extend(_persist_call_args(call)["messages"])
        return messages

    @staticmethod
    def _messages_with_part(persisted_msgs_list: list, msg_type: type, part_type: type) -> list:
        """Messages of msg_type in the persisted list carrying at least one part of part_type."""
        return [
            m for m in persisted_msgs_list
            if isinstance(m, msg_type) and any(isinstance(p, part_type) for p in m.parts)
        ]

    @staticmethod
    def _assert_no_duplicates(persisted_msgs_list: list) -> None:
        """Each message object must appear at most once in the persisted message list."""
        for i in range(len(persisted_msgs_list)):
            for j in range(i + 1, len(persisted_msgs_list)):
                assert persisted_msgs_list[i] != persisted_msgs_list[j], (
                    f"Duplicate message at indices {i} and {j}: {persisted_msgs_list[i]!r}"
                )

    @staticmethod
    def _assert_no_orphans(persisted_msgs_list: list) -> None:
        """Every ToolCallPart must have a matching ToolReturnPart."""
        tool_call_ids: set[str] = set()
        response_ids: set[str] = set()
        for msg in persisted_msgs_list:
            if isinstance(msg, ModelResponse):
                for part in msg.parts:
                    if isinstance(part, ToolCallPart):
                        tool_call_ids.add(part.tool_call_id)
            elif isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, ToolReturnPart):
                        response_ids.add(part.tool_call_id)
        orphans = tool_call_ids - response_ids
        assert not orphans, f"Orphaned ToolCallPart IDs with no matching return: {orphans}"


class TestHandleMessagePersistenceBehavior(_PersistenceAndCancellationTestBase):
    """Persistence contract tests using a real pydantic-ai Agent + FunctionModel."""

    async def test_happy_path_persists_full_message_list(self, client: AsyncClient):
        """
        Persisted message list contains all four message types in causal order.

        Uses a real pydantic-ai Agent so new_messages() reflects actual pydantic-ai
        message structure.  Validates the full pipeline against the real library.
        
        A more detailed/stronger version of the basic persistence test in TestHandleMessage.
        """
        fake_history = [ModelRequest(parts=[UserPromptPart(content="prior turn")])]
        self.mock_deserialize_msgs.return_value = fake_history
        events = await stream_and_collect(client, self.agent_record.id)
        event_types = [e["event"] for e in events]
        assert "Error" not in event_types, f"Unexpected Error event: {events}"
        # Sanity check: ensure history made it in 
        # history + new user prompt combined into one ModelRequest by pydantic-ai
        assert_ModelMessage_list_eq(
            self.function_agent.calls[0],
            [ModelRequest(parts=[UserPromptPart(content="prior turn"), UserPromptPart(content=add_timestamp_prefix(DEFAULT_USER_MESSAGE))])],
        )

        persisted_msgs_list = self._list_persisted_messages(self.mock_persist_messages)

        # Based on the construction of this list, this assertion checks:
        # - expected content persisted
        # - no dupes
        # - no orphaned tool calls
        # - old history not persisted
        expected_msg_list = [
            ModelRequest(parts=[UserPromptPart(content=add_timestamp_prefix(DEFAULT_USER_MESSAGE))]),
        ] + FunctionModelTestAgent.DEFAULT_EXPECTED_TOTAL_MODELMSGS
        assert_ModelMessage_list_eq(persisted_msgs_list, expected_msg_list)

        # These are now sanity checks due to strength of above hard coded comparison
        self._assert_no_duplicates(persisted_msgs_list)
        self._assert_no_orphans(persisted_msgs_list)


    def _get_messages_from_last_persist_call(self) -> list:
        return _persist_call_args(self.mock_persist_messages.call_args_list[-1])["messages"]

    async def test_persists_as_complete_msgs_come_in(self, client: AsyncClient):
        """
        Persistence happens incrementally: tool call + return pairs are committed as they
        complete, not only at end-of-run.

        Atomicity requirement: ToolCallPart and ToolReturnPart must always appear in the same
        persist_messages call — the route must never persist a bare ToolCallPart without its
        corresponding return (which would appear as an orphan in TUI history polling).
        
        TODO(low priority): Is there a gap in coverage here where the route might just be persisting the first tool pair over and over and we wouldn't
        know since they're identical? In isolation, yes, but maybe the other tests preclude that possibility by having more unique contents 
        """
        self.function_agent.set_steps(FunctionModelTestAgent.THREE_TOOL_CALL_STEPS)
        self.function_agent.block_in_tool = True

        stream_task = asyncio.create_task(stream_and_collect(client, self.agent_record.id))

        # --- Tool 1: model emits ToolCallPart, tool is blocking ---
        await asyncio.wait_for(self.function_agent.tool_entered.wait(), timeout=5.0)
        # NOTE: user message may end up persisted together with first tool pair — adjust counts
        # below if implementation batches them rather than persisting user message upfront.
        assert self.mock_persist_messages.call_count == 1
        assert_ModelMessage_list_eq(
            self._get_messages_from_last_persist_call(),
            [ModelRequest(parts=[UserPromptPart(content=add_timestamp_prefix(DEFAULT_USER_MESSAGE))])],
        )
        self.function_agent.tool_entered.clear()  # consume signal before resuming to avoid stale wait
        self.function_agent.resume_tool_exec.set()

        # --- Check persistence of Tool pairs 1 & 2:---
        # Every time we hit a tool_entered Event, the tool call which triggered that event is *not* available to persist yet
        # So the number of expected persisted tool call/returns lags the number of times we've hit tool_entered by 1
        for i in range(2, 4):
            await asyncio.wait_for(self.function_agent.tool_entered.wait(), timeout=5.0)
            assert self.mock_persist_messages.call_count == i, (
                f"Tool call/return pair {i} should be persisted as soon as the return is available"
            )
            assert_ModelMessage_list_eq(self._get_messages_from_last_persist_call(), FunctionModelTestAgent.EXPECTED_TOOL_PAIR)
            self.function_agent.tool_entered.clear()  # consume signal before resuming to avoid stale wait
            self.function_agent.resume_tool_exec.set()

        # The end of the final loop iter freed up the last tool call/return pair
        assert_ModelMessage_list_eq(self._get_messages_from_last_persist_call(), FunctionModelTestAgent.EXPECTED_TOOL_PAIR)

        # --- Run complete ---
        events = await asyncio.wait_for(stream_task, timeout=5.0)
        assert "Error" not in [e["event"] for e in events], f"Unexpected Error event: {events}"

        assert self.mock_persist_messages.call_count == 5
        assert_ModelMessage_list_eq(self._get_messages_from_last_persist_call(), [FunctionModelTestAgent.THREE_TOOL_CALL_EXPECTED_MSGS[-1]])

        # Aggregate: full flattened message list must be complete and well-formed (sanity check)
        persisted_msgs_list = self._list_persisted_messages(self.mock_persist_messages)
        expected_msg_list = [
            ModelRequest(parts=[UserPromptPart(content=add_timestamp_prefix(DEFAULT_USER_MESSAGE))]),
        ] + FunctionModelTestAgent.THREE_TOOL_CALL_EXPECTED_MSGS
        assert_ModelMessage_list_eq(persisted_msgs_list, expected_msg_list)
        self._assert_no_orphans(persisted_msgs_list)

    async def test_persist_survives_mid_run_exception(self, client: AsyncClient):
        """
        Completed work (tool call/return pair) is persisted and committed before the crash.
        The route surfaces an Error SSE and calls rollback to clear any uncommitted state —
        committed work is unaffected by the rollback.
        """
        self.function_agent.set_steps(FunctionModelTestAgent.CRASH_STEPS)

        events = await stream_and_collect(client, self.agent_record.id)
        event_types = [e["event"] for e in events]
        assert "Error" in event_types, "Expected Error SSE after mid-run exception"

        assert self.mock_persist_messages.call_count >= 1, (
            "persist_messages must be called even when the run crashes mid-stream"
        )

        persisted_msgs_list = self._list_persisted_messages(self.mock_persist_messages)

        expected_msg_list = [
            ModelRequest(parts=[UserPromptPart(content=add_timestamp_prefix(DEFAULT_USER_MESSAGE))]),
        ] + FunctionModelTestAgent.CRASH_EXPECTED_PARTIAL_MODELMSGS
        assert_ModelMessage_list_eq(persisted_msgs_list, expected_msg_list)

        self._assert_no_orphans(persisted_msgs_list)  # sanity check


    async def test_error_sse_on_persist_failure(self, client: AsyncClient):
        """persist_messages failure aborts the stream and yields Error SSE.

        Uses a real pydantic-ai Agent (default steps) so stream.new_messages() populates
        and the incremental persist path is exercised. The first persist call raises,
        which should propagate out of the stream loop and emit Error SSE. (Uncommitted
        state is discarded structurally — write_scope rolls back on exception.)
        """
        self.mock_persist_messages.side_effect = RuntimeError("DB write failed")

        sse_events = await stream_and_collect(client, self.agent_record.id)

        assert sse_events[-1]["event"] == "Error"

    async def test_enqueued_message_is_persisted(self, client: AsyncClient):
        """Mid-turn ctx.enqueue() produces an adjacent ModelRequest that must be persisted.

        When dummy_tool calls ctx.enqueue(UserPromptPart(...)), pydantic-ai appends a new
        ModelRequest to the captured messages list adjacent to the MR_tool_return. This
        exercises the case where adjacent ModelRequests arise *during* the turn itself,
        not from history.

        Asserts that both the enqueued UserPromptPart and the final ModelResponse are
        persisted — i.e. the enqueued message is not swallowed.
        """
        self.function_agent.enqueue_from_tool = True

        events = await stream_and_collect(client, self.agent_record.id)
        assert "Error" not in [e["event"] for e in events], f"Unexpected Error event: {events}"

        persisted_msgs_list = self._list_persisted_messages(self.mock_persist_messages)

        expected_msg_list = [
            ModelRequest(parts=[UserPromptPart(content=add_timestamp_prefix(DEFAULT_USER_MESSAGE))]),
            ModelResponse(parts=[ThinkingPart(content=FunctionModelTestAgent.THINKING_TEXT),
                                  TextPart(content=FunctionModelTestAgent.PRE_TOOL_TEXT),
                                  FunctionModelTestAgent.DUMMY_TOOL_CALL_PART]),
            ModelRequest(parts=[FunctionModelTestAgent.DUMMY_TOOL_RETURN_PART]),
            ModelRequest(parts=[UserPromptPart(content=FunctionModelTestAgent.ENQUEUED_WARNING_TEXT)]),
            ModelResponse(parts=[TextPart(content=FunctionModelTestAgent.COMPLETION_TEXT)]),
        ]
        assert_ModelMessage_list_eq(persisted_msgs_list, expected_msg_list)

    async def test_persistence_only_on_checkpoint_events(self, agent_deps: AgentDeps):
        """Persistence fires only on PartStartEvent, ToolResultEvent, and AgentRunResultEvent.

        Guards against the checkpoint gate being removed or broadened. Uses enqueue_from_tool
        to emit EnqueuedMessagesEvent with a non-empty new_messages() slice — if the gate
        were removed, persist would fire on that event instead of waiting for PartStartEvent.

        Drives run_stateful_agent directly (not HTTP) for access to raw event types.
        """
        self.function_agent.enqueue_from_tool = True

        # Track which event type was most recently yielded when persist_messages is called
        persist_event_types: list[type] = []
        all_events: list = []

        original_side_effect = self.mock_persist_messages.side_effect
        async def _track_event(*args, **kwargs):
            persist_event_types.append(type(all_events[-1]))
            if original_side_effect:
                return await original_side_effect(*args, **kwargs)
            return None
        self.mock_persist_messages.side_effect = _track_event

        run_resources = AgentRunResources(
            agent=self.function_agent.agent,
            deps=agent_deps,
            cancellation_token=CancellationToken(),
        )
        async for event in run_stateful_agent(run_resources, "test"):
            all_events.append(event)

        # Verify EnqueuedMessagesEvent was actually emitted (the non-checkpoint event we're guarding)
        event_types = [type(e) for e in all_events]
        assert EnqueuedMessagesEvent in event_types, (
            "EnqueuedMessagesEvent not in stream — test setup issue"
        )

        # The gate should ensure persist fires only on checkpoint events, not EnqueuedMessagesEvent
        # If the gate were removed, EnqueuedMessagesEvent would appear in persist_event_types
        assert persist_event_types == [
            PartStartEvent,           # user prompt persisted
            FunctionToolResultEvent,  # tool response + return persisted
            PartStartEvent,           # enqueued message persisted (gate delays until here)
            AgentRunResultEvent,      # final response persisted
        ], f"Unexpected persist triggers: {persist_event_types}"


# ---------------------------------------------------------------------------
# TestCancellation
# ---------------------------------------------------------------------------

class TestCancellation(_PersistenceAndCancellationTestBase):
    """Cancellation contract tests.

    Uses a blocking tool for deterministic timing: the tool signals 'tool_entered'
    when it starts and waits on 'release' before returning, letting the test act
    precisely while the tool is in flight.

    test_graceful_cancel: xfail pending cancel route + _cancel_signals implementation.

    Corner case — ToolCallPart buffered but not yet consumed as ToolCallEvent:
    pydantic-ai appends ModelResponse([ToolCallPart]) to stream.new_messages()
    BEFORE emitting ToolCallEvent to the consumer. If cancel is serviced in this
    narrow window, new_messages() may contain a bare ToolCallPart with no return.
    This is a non-issue: the route passes messages as-is to persist_messages,
    which already has orphan sanitization logic and will drop the unpaired ToolCallPart.
    No dedicated test needed — either the ToolCallPart ends up in new_messages() and
    persist_messages eats it, or it never made it there at all.
    """

    # NOTE: Ideally this would be a ModelRequest (user message), but pydantic-ai merges consecutive
    # ModelRequests, breaking cursor-based persistence. Using ModelResponse avoids the merge.
    # Consider switching back after migrating to agent.iter().
    CANCEL_NOTICE = ModelRequest(parts=[UserPromptPart(content=format_system_alert("Turn cancelled by user."))])

    async def test_cancel_no_active_run_returns_409(self, client: AsyncClient):
        """Cancel route returns 409 when no run is active for the given agent_id."""
        response = await client.post(f"/agents/{self.agent_record.id}/cancel")
        assert response.status_code == 409

    async def _test_cancel_during_tool_exec(self, client: AsyncClient) -> None:
        """Execute cancel-during-tool scenario with full assertions.
        
        Reusable helper for tests that need this scenario as a building block.
        """
        self.function_agent.block_in_tool = True

        # Start the SSE stream as a background task so we can interleave cancel.
        stream_task = asyncio.create_task(
            stream_and_collect(client, self.agent_record.id)
        )

        await asyncio.wait_for(self.function_agent.tool_entered.wait(), timeout=5.0)

        cancel_response = await client.post(f"/agents/{self.agent_record.id}/cancel")

        assert cancel_response.status_code == 202, (
            f"Cancel route must return 202; got {cancel_response.status_code}"
        )

        # With CancellationToken, cancel fires immediately — no need to resume the tool.
        # The await inside the tool checks the token and raises RunCancelled.
        await asyncio.wait_for(stream_task, timeout=5.0)

        persisted_msgs_list = self._list_persisted_messages(self.mock_persist_messages)

        # With CancellationToken, cancel fires immediately — the tool is interrupted mid-execution.
        # The runner passes RunCancelled.new_messages() to persist_messages, which includes:
        # 1. User prompt
        # 2. ModelResponse with tool call
        # 3. ModelRequest with state='interrupted' and empty parts (tool didn't complete)
        # 4. Cancel notice
        # Note: persist_messages will run repair_messages() to synthesize the missing tool return,
        # but we're testing what the runner passes IN, not what gets persisted after repair.
        expected_msg_list: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content=add_timestamp_prefix(DEFAULT_USER_MESSAGE))]),
            ModelResponse(parts=[ThinkingPart(content=FunctionModelTestAgent.THINKING_TEXT), 
                                 TextPart(content=FunctionModelTestAgent.PRE_TOOL_TEXT),
                                 FunctionModelTestAgent.DUMMY_TOOL_CALL_PART]),
            ModelRequest(parts=[], state='interrupted'),  # Tool interrupted before return
            self.CANCEL_NOTICE,
        ]
        assert_ModelMessage_list_eq(persisted_msgs_list, expected_msg_list)
        # Note: orphan check removed — the interrupted message IS an "orphan" by design,
        # but persist_messages will synthesize the missing return via repair_messages().

    async def test_cancel_during_tool_exec(self, client: AsyncClient):
        """
        CONTRACT: cancel interrupts the in-flight tool immediately via CancellationToken.

        Covers requirements:
            — CancellationToken fires at next await, interrupting tool mid-execution
            — RunCancelled.new_messages() contains state='interrupted' marker
            — persist_messages will synthesize missing tool return via repair_messages()
            — cancellation notice wrapped in <system_alert> tags is persisted
            — cancel is delivered via POST /agents/{id}/cancel
        """
        await self._test_cancel_during_tool_exec(client)

    async def test_multiple_runs_with_cancellation(self, client: AsyncClient):
        """
        After a cancel, subsequent runs must work correctly.

        Covers:
            — cancellation_token is cleared after run completes
            — persistence doesn't break from any funny business with the cancellation notice.
        """
        await self._test_cancel_during_tool_exec(client)
        post_cancel_history = []
        for i in range(3):
            post_cancel_history.extend(self._list_persisted_messages(self.mock_persist_messages))

            self.mock_persist_messages.reset_mock()
            self.function_agent.reset_for_new_run()
            self.mock_deserialize_msgs.return_value = post_cancel_history

            # Another run with post-cancel history — should pass same assertions even with accumualted history
            await self._test_cancel_during_tool_exec(client)

    async def test_cancel_during_text_streaming(self, client: AsyncClient):
        """
        Cancel received while the model is mid-text-streaming (after a completed thinking step,
        before the tool call chunk arrives).

        With CancellationToken, cancel fires immediately at the next await. The partial response
        (thinking + text chunks already streamed) is captured with state='interrupted'.
        """
        self.function_agent.block_in_stream = True
        stream_task = asyncio.create_task(
            stream_and_collect(client, self.agent_record.id)
        )

        # --- Let thinking chunk (chunk 1 of DEFAULT_STEPS step 1) through ---
        await asyncio.wait_for(self.function_agent.chunk_emitted.wait(), timeout=5.0)
        self.function_agent.chunk_emitted.clear()
        self.function_agent.resume_stream.set()

        # --- Text chunk (chunk 2) has been yielded — fire cancel before tool call (chunk 3) ---
        await asyncio.wait_for(self.function_agent.chunk_emitted.wait(), timeout=5.0)
        cancel_response = await client.post(f"/agents/{self.agent_record.id}/cancel")
        assert cancel_response.status_code == 202
        self.function_agent.chunk_emitted.clear()
        # With CancellationToken, cancel fires immediately — no need to resume the stream.
        await asyncio.wait_for(stream_task, timeout=5.0)

        persisted_msgs_list = self._list_persisted_messages(self.mock_persist_messages)

        # With CancellationToken, the partial response (thinking + text chunks already streamed)
        # is captured with state='interrupted'. The tool call chunk hadn't arrived yet.
        expected_msg_list: list[ModelMessage] = [
            ModelRequest(parts=[UserPromptPart(content=add_timestamp_prefix(DEFAULT_USER_MESSAGE))]),
            ModelResponse(parts=[
                ThinkingPart(content=FunctionModelTestAgent.THINKING_TEXT),
                TextPart(content=FunctionModelTestAgent.PRE_TOOL_TEXT),
            ], state='interrupted'),
            self.CANCEL_NOTICE,
        ]
        assert_ModelMessage_list_eq(persisted_msgs_list, expected_msg_list)

    async def test_cancel_returns_409_when_no_token(self, client: AsyncClient, app):
        """/cancel returns 409 when cancellation_token is None.

        The cancel route checks cancellation_token, not lock state — an agent can have
        its lock held by a CRUD route without an active run.
        """
        agent_app_state = app.state.agent_app_state_reg[self.agent_record.id]

        # Clear the token (FunctionModelTestAgent sets it when overriding run_resources)
        saved_token = agent_app_state.cancellation_token
        agent_app_state.cancellation_token = None
        try:
            response = await client.post(f"/agents/{self.agent_record.id}/cancel")
            assert response.status_code == 409, "/cancel should return 409 when no active run (token is None)"
        finally:
            agent_app_state.cancellation_token = saved_token


# ---------------------------------------------------------------------------
# Rendezvous regression guard (standalone — no class fixtures needed)
# ---------------------------------------------------------------------------

async def test_rendezvous_tool_does_not_start_before_event_consumed():
    """Regression guard: pydantic-ai rendezvous semantics.

    Property: a tool does NOT begin executing until its ToolCallEvent has
    been consumed by the caller.  Our cancel strategy depends entirely on this —
    we can break out of the event stream BEFORE consuming ToolCallEvent
    and guarantee the tool has not started (and therefore cancel without orphaning it).

    Drives a real Agent directly (no HTTP route) to isolate the pydantic-ai behaviour.
    """
    _PYDANTIC_AI_VERSION = importlib.metadata.version("pydantic-ai")
    # Rendezvous semantics previously confirmed on pydantic-ai 1.104.0
    # If this test starts failing after a pydantic-ai upgrade, the cancel strategy must
    # be re-evaluated before shipping.

    test_agent = FunctionModelTestAgent()
    test_agent.block_in_tool = True
    agent = test_agent.agent

    async with asyncio.timeout(5.0):
        async with agent.run_stream_events("test", message_history=[]) as stream:
            events_iter = stream.__aiter__()

            # Consume events strictly before ToolCallEvent.
            # ToolCallEvent is emitted only after the stream function's generator
            # is exhausted, so at least one PartStartEvent/PartDeltaEvent precedes it.
            event = await events_iter.__anext__()
            pre_tool_event_seen = False

            while not isinstance(event, ToolCallEvent):
                pre_tool_event_seen = True
                # THE INVARIANT: until ToolCallEvent is consumed, the tool
                # must not have started (producer is blocked on the rendezvous send).
                # Yield real time to the event loop to let the producer attempt to advance.
                await asyncio.sleep(0.2)
                assert not test_agent.tool_entered.is_set(), (
                    f"Rendezvous violated: blocking_tool started before "
                    f"ToolCallEvent was consumed "
                    f"(pydantic-ai {_PYDANTIC_AI_VERSION}). "
                    f"Cancel strategy must be re-evaluated."
                )
                event = await events_iter.__anext__()
            
            await asyncio.wait_for(test_agent.tool_entered.wait(), timeout=2) # Tool should execute now that we popped the ToolCallEvent off
            test_agent.resume_tool_exec.set()

            assert pre_tool_event_seen, (
                "No events appeared before ToolCallEvent — "
                "the rendezvous invariant was never exercised. "
                "Check whether pydantic-ai changed its event ordering."
            )

            # ToolCallEvent consumed: tool is now allowed to start.
            # Drain remaining events to allow clean context-manager teardown.
            async for _ in stream:
                pass


class TestRunStatefulAgentCompaction(_BaseRouteTest):
    """Compaction interrupt-and-resume behavior in run_stateful_agent.

    Drives run_stateful_agent directly (bypassing HTTP) for precise control
    over the compaction loop. Inherits _BaseRouteTest patches for
    is_compaction_needed, compact, persist_messages, load_messages, and
    deserialize_messages.

    NOTE: These tests cover the temporary stand-in compaction implementation
    and will be replaced when agentic compaction lands.
    """

    @pytest.fixture(autouse=True)
    def _setup(self, agent_record, test_engine):
        self.test_agent = FunctionModelTestAgent()
        # Extra COMPLETION_TEXT step for compaction resume (pydantic-ai calls model
        # to process tool result, then resume needs another step) TODO: Remove when refactor to elim wasteful call complete (I think)
        self.test_agent.set_steps(FunctionModelTestAgent.DEFAULT_STEPS + [FunctionModelTestAgent.COMPLETION_TEXT])
        self._deps = make_deps(test_engine, agent_record)

    def _make_run_resources(self) -> AgentRunResources:
        """Build AgentRunResources for direct runner calls."""
        return AgentRunResources(
            agent=self.test_agent.agent,
            deps=self._deps,
            cancellation_token=CancellationToken(),
        )

    async def _run_agent_to_completion(self, user_prompt: str = "test") -> list:
        return [event async for event in run_stateful_agent(
            self._make_run_resources(), user_prompt
        )]

    async def test_compaction_interrupts_turn_and_resumes(self):
        """Threshold crossed during a turn → compact fires, agent is resumed and completes.

        DEFAULT_STEPS: tool call on step 1, text completion on step 2.
        Compaction fires after the first step's tool returns; the resumed turn
        runs step 2 and completes normally.
        """
        # Return True until compact has fired once; False thereafter.
        self.mock_needs_compact.side_effect = lambda *_: not self.mock_compact.called

        events = await self._run_agent_to_completion()

        self.mock_compact.assert_called_once()
        assert len(self.test_agent.calls) == 3, "agent should run 3x: initial tool call + tool result processing + one resume"
        assert isinstance(events[-1], AgentRunResultEvent)

    async def test_passes_static_compiled_system_prompt_and_refreshes_after_compaction(self):
        """run_stateful_agent passes compiled_system_prompt as static instructions (dynamic=False)
        and picks up the newly compiled prompt when mid-turn compaction restarts the loop."""
        async with self._deps.write_scope() as txn:
            txn.agent_record.compiled_system_prompt = "Prompt v1"

        async def _compact_and_recompile(deps: AgentDeps) -> None:
            async with deps.write_scope() as txn:
                txn.agent_record.compiled_system_prompt = "Prompt v2"

        self.mock_compact.side_effect = _compact_and_recompile
        self.mock_needs_compact.side_effect = lambda *_: not self.mock_compact.called

        events = await self._run_agent_to_completion()

        assert isinstance(events[-1], AgentRunResultEvent)
        self.mock_compact.assert_called_once()
        assert len(self.test_agent.call_infos) == 3

        # Pre-compaction calls (initial + prefetched tool-result step) get v1 as static (dynamic=False)
        for info in self.test_agent.call_infos[:2]:
            assert info.model_request_parameters.instruction_parts == [
                InstructionPart(content="Prompt v1", dynamic=False)
            ]
        # Post-compaction resumed run re-reads deps.agent_record and gets v2 as static (dynamic=False)
        assert self.test_agent.call_infos[2].model_request_parameters.instruction_parts == [
            InstructionPart(content="Prompt v2", dynamic=False)
        ]

    async def test_only_interrupts_directly_after_tool_return(self):
        """
        We constrain compact to only fire directly after a tool return or a final event. This is to avoid orphaning tool calls,
        and also attempting to minimize how much generation we possibly discard. Note that this doesn't discard 0 generation
        with the current impl, as we need to switch to agent.iter for that level of control. run_stream_events likely forms a new request
        as soon as we pull the ToolResultEvent off the iterator (or possibly before). This is a temporary wastefulness we accept.
        """
        self.mock_needs_compact.return_value = True  # stress test the event type guard

        expected_compact_call_ct = 0
        async for event in run_stateful_agent(self._make_run_resources(), "test"):
            # When the ToolResultEvent is yielded, run_stateful_agent will be suspended at the yield point which is *before* the compaction check
            # inspects the last yielded event. Thus we expect compact to have been called once run_stateful_agent has been resumed after yielding that event.
            assert self.mock_compact.call_count == expected_compact_call_ct
            if isinstance(event, ToolResultEvent):
                expected_compact_call_ct += 1
            elif isinstance(event, AgentRunResultEvent):
                expected_compact_call_ct += 1

        assert self.mock_compact.call_count == expected_compact_call_ct

    async def test_no_resume_if_turn_ends_naturally(self):
        """Compact runs after a naturally-completed turn but the agent is not resumed.

        A turn that ends with AgentRunResultEvent (not an interruption) should
        trigger compaction if the threshold is crossed at that moment, but must
        not start a new turn.

        The compaction check fires AFTER yield inside the event loop, so we can
        enable is_compaction_needed from the consumer side on AgentRunResultEvent
        to simulate the threshold being crossed exactly at natural turn end.
        """
        self.test_agent.set_steps([FunctionModelTestAgent.COMPLETION_TEXT])
        # Return True only after the natural turn end has been observed by the consumer.
        # Prevents is_compaction_needed from firing early and interrupting the turn.
        natural_end_seen = [False]
        self.mock_needs_compact.side_effect = lambda *_: natural_end_seen[0]

        async for event in run_stateful_agent(self._make_run_resources(), "test"):
            if isinstance(event, AgentRunResultEvent):
                natural_end_seen[0] = True

        self.mock_compact.assert_called()
        assert len(self.test_agent.calls) == 1, "agent must not be resumed after a natural turn end"

    async def test_multiple_compactions_in_single_run(self):
        """The interrupt-and-resume loop handles back-to-back compactions correctly.

        Each interrupted turn is compacted and resumed; the loop exits only
        when is_compaction_needed returns False.
        """
        # Two tool-call steps to interrupt, then a completion to exit naturally.
        self.test_agent.set_steps([
            FunctionModelTestAgent.TOOL_CALL,
            FunctionModelTestAgent.TOOL_CALL,
            FunctionModelTestAgent.COMPLETION_TEXT,
        ])
        # Return True until compact has fired twice; False thereafter.
        self.mock_needs_compact.side_effect = lambda *_: self.mock_compact.call_count < 2

        events = await self._run_agent_to_completion()

        assert self.mock_compact.call_count == 2
        assert len(self.test_agent.calls) == 3, "agent should run three times: original + two resumes"
        assert isinstance(events[-1], AgentRunResultEvent)

    async def test_resumed_run_persists_new_messages_not_stale(self):
        """After compaction+resume, only new messages are persisted — not history, not stale content.

        Simulates the compaction dynamic: iteration 1 has prior history, compaction fires
        after a tool call, then iteration 2 loads post-compaction history. Asserts the exact
        set of persisted messages: all newly generated content from both iterations, none of
        the history items.

        Origin: This test was initially written while investigating a send_message history
        corruption bug related to state bleed caused by send_message impl. The bug-specific parts were later extracted
        to a dedicated send_message test; this version covers general compaction+resume
        persistence behavior.
        """
        F = FunctionModelTestAgent
        # Use THREE_TOOL_CALL_STEPS: multiple tool calls across both iterations exercises
        # the full persistence flow (PartStartEvent, ToolResultEvent, AgentRunResultEvent paths).
        self.test_agent.set_steps(F.THREE_TOOL_CALL_STEPS)
        
        history_iter1 = [
            ModelRequest(parts=[UserPromptPart(content="old question 1")]),
            ModelResponse(parts=[TextPart(content="old response 1")]),
            ModelRequest(parts=[UserPromptPart(content="old question 2")]),
            ModelResponse(parts=[TextPart(content="old response 2")]),
        ]
        history_iter2 = [
            ModelRequest(parts=[UserPromptPart(content="second iter question")]),
            ModelResponse(parts=[TextPart(content="second iter resp")]),
        ]
        self.mock_deserialize_msgs.side_effect = [history_iter1, history_iter2]

        # Compact fires after the first tool return, then stops
        self.mock_needs_compact.side_effect = lambda *_: not self.mock_compact.called

        events = await self._run_agent_to_completion()

        # Basic flow assertions
        self.mock_compact.assert_called_once()
        # 4 model calls total: iter1 makes 2 (step 0 + pydantic-ai prefetches step 1 when the
        # ToolResultEvent is pulled off the iterator — its response is discarded on compaction
        # break; known wastefulness documented in test_only_interrupts_directly_after_tool_return).
        # iter2 therefore runs steps 2-3, not 1-3.
        assert len(self.test_agent.calls) == 4, "agent should be called 4 times across both iterations"
        assert isinstance(events[-1], AgentRunResultEvent)

        # Expected: only newly generated messages, not loaded history
        # Iter 1: user prompt + tool call + tool return (persisted before compaction)
        # Iter 2: resume notice + ONE tool pair + completion (second pair's step was prefetch-discarded)
        expected = [
            # Iter 1 content
            ModelRequest(parts=[UserPromptPart(content=add_timestamp_prefix("test"))]),
            ModelResponse(parts=[F.DUMMY_TOOL_CALL_PART]),
            ModelRequest(parts=[F.DUMMY_TOOL_RETURN_PART]),
            # Iter 2 content
            ModelRequest(parts=[UserPromptPart(content=COMPACTION_RESUME_NOTICE)]),
            ModelResponse(parts=[F.DUMMY_TOOL_CALL_PART]),
            ModelRequest(parts=[F.DUMMY_TOOL_RETURN_PART]),
            ModelResponse(parts=[TextPart(content=F.COMPLETION_TEXT)]),
        ]
        B = _PersistenceAndCancellationTestBase
        actual = B._list_persisted_messages(self.mock_persist_messages)
        assert_ModelMessage_list_eq(actual, expected)

    async def test_cancel_during_compact_aborts_run(self):
        """Cancel arriving during compact() aborts Run 2 and persists cancel notice.

        Exercises the edge case where /cancel fires between Run 1's compaction and Run 2's
        model entry. With CancellationToken, pydantic-ai aborts before model entry, so
        only the cancel notice from Run 2 gets persisted (the user_prompt isn't in
        e.new_messages() yet — accepted tradeoff documented in runner.py).
        """
        self.mock_needs_compact.side_effect = lambda *_: not self.mock_compact.called

        # Capture the token and cancel it during compact
        captured_token = None

        async def _cancel_during_compact(deps: AgentDeps) -> None:
            nonlocal captured_token
            if captured_token:
                captured_token.cancel()

        self.mock_compact.side_effect = _cancel_during_compact

        run_resources = self._make_run_resources()
        captured_token = run_resources.cancellation_token

        events = [event async for event in run_stateful_agent(run_resources, "test")]

        # Compaction fired (which cancelled the token)
        self.mock_compact.assert_called_once()
        # Run 2 never called the model (pydantic-ai aborted on pre-cancelled token)
        assert len(self.test_agent.calls) == 2, "Run 2 should NOT call model — only Run 1's initial + tool-result prefetch"
        # Cancel notice was persisted
        persisted = _PersistenceAndCancellationTestBase._list_persisted_messages(self.mock_persist_messages)
        cancel_notices = [
            m for m in persisted
            if isinstance(m, ModelRequest)
            and any(isinstance(p, UserPromptPart) and "cancelled" in p.content for p in m.parts)
        ]
        assert len(cancel_notices) == 1, "Cancel notice should be persisted exactly once"


@pytest.mark.xfail(
    strict=False,
    reason=(
        "TODO (low priority): requires a custom pydantic-ai Model subclass to produce "
        "ModelResponse(parts=[]). FunctionModel cannot reproduce this scenario — its "
        "stream validation requires at least one yielded item. Likely breaks on the "
        "agent.iter rewrite anyway. Fix is verified in production via Haiku live logs."
    ),
)
async def test_empty_model_response_parts_does_not_crash():
    """Runner handles ModelResponse(parts=[], finish_reason='end_turn') without IndexError.

    Real Anthropic models return an empty response when the agent ends its turn silently
    after a tool call (no content blocks). The last_part_of_last_msg guard in runner.py
    must handle messages[-1].parts being empty, otherwise IndexError on AgentRunResultEvent.

    Trigger confirmed: Haiku live log showed ModelResponse(parts=[], finish_reason='end_turn',
    provider_response_id='msg_...') followed by IndexError at runner.py line 154.
    Fix: `messages[-1].parts[-1] if (messages and messages[-1].parts) else None`.
    """
    pytest.fail("not yet implemented")


# ---------------------------------------------------------------------------
# Shared FunctionModel stream helpers (used by MCP, memory, and parallel tests)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _ToolCallSpec:
    name: str
    call_id: str
    args: dict[str, Any] | str = "{}"

    def to_call_part(self) -> ToolCallPart:
        return ToolCallPart(
            tool_name=self.name,
            args=self.args if isinstance(self.args, str) else json.dumps(self.args),
            tool_call_id=self.call_id,
        )

    def to_return_part(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
        outcome: Literal["success", "failed", "denied", "interrupted", "retried", "skipped"] = "success",
    ) -> ToolReturnPart:
        return ToolReturnPart(
            tool_name=self.name,
            content=content,
            tool_call_id=self.call_id,
            metadata=metadata,
            outcome=outcome,
        )


def _delta_tool_calls(*calls: _ToolCallSpec) -> DeltaToolCalls:
    """Build a DeltaToolCalls batch from _ToolCallSpec entries."""
    return DeltaToolCalls({
        i: DeltaToolCall(
            name=call.name,
            json_args=call.args if isinstance(call.args, str) else json.dumps(call.args),
            tool_call_id=call.call_id,
        )
        for i, call in enumerate(calls)
    })


def _scripted_stream(*steps):
    """FunctionModel stream yielding one scripted step per invocation (last step repeats)."""
    step_index = 0

    async def stream_fn(messages: list, info: AgentInfo):
        nonlocal step_index
        step = steps[min(step_index, len(steps) - 1)]
        step_index += 1
        if isinstance(step, (list, tuple)):
            for chunk in step:
                yield chunk
        else:
            yield step

    return stream_fn


# ---------------------------------------------------------------------------
# MCP connection/handling tests
# ---------------------------------------------------------------------------

class TestMCPTools(_BaseRouteTest):
    """Integration tests for MCP toolset functionality.

    Tests both that toolsets flow correctly through the runner and that
    MCP tools can be called and return results.
    """

    # Constants for MCP tool call test
    MCP_TOOL_NAME = "mcp_read_file"
    MCP_TOOL_ARGS = '{"path": "/test/file.txt"}'
    MCP_TOOL_CALL_ID = "mcp-call-1"
    MCP_EXPECTED_RETURN = "contents of /test/file.txt"

    def _build_agent(self, stream_fn, in_process_mcp_toolset):
        """Build test agent with specified stream function."""
        return Agent(
            FunctionModel(stream_function=stream_fn),
            tools=[local_dummy_tool],
            toolsets=[in_process_mcp_toolset],
        )

    @pytest.fixture
    def completion_agent(self, in_process_mcp_toolset):
        """Agent that completes without tool calls."""
        return self._build_agent(
            _scripted_stream(FunctionModelTestAgent.COMPLETION_TEXT),
            in_process_mcp_toolset,
        )

    @pytest.fixture
    def tool_call_agent(self, in_process_mcp_toolset):
        """Agent that calls the MCP tool then completes."""
        return self._build_agent(
            _scripted_stream(
                _delta_tool_calls(_ToolCallSpec(self.MCP_TOOL_NAME, self.MCP_TOOL_CALL_ID, self.MCP_TOOL_ARGS)),
                FunctionModelTestAgent.COMPLETION_TEXT,
            ),
            in_process_mcp_toolset,
        )

    async def test_toolsets_reach_persist_messages(self, agent_deps, completion_agent):
        """Both FunctionToolset and MCPToolset must be present in every persist_messages call."""
        run_resources = AgentRunResources(agent=completion_agent, deps=agent_deps, cancellation_token=CancellationToken())
        async for _ in run_stateful_agent(run_resources, "hello"):
            pass

        assert self.mock_persist_messages.called, "persist_messages must be called at least once"
        for call in self.mock_persist_messages.call_args_list:
            toolsets = _persist_call_args(call)["toolsets"]
            function_toolsets = [ts for ts in toolsets if isinstance(ts, FunctionToolset)]
            mcp_toolsets = [ts for ts in toolsets if isinstance(ts, MCPToolset)]
            assert len(function_toolsets) == 1, "Expected exactly one FunctionToolset"
            assert len(mcp_toolsets) == 1, "Expected exactly one MCPToolset"
            assert len(toolsets) == 2, "Expected exactly two toolsets total"

    async def test_mcp_tool_call_returns_expected_result(self, agent_deps, tool_call_agent):
        """MCP tool can be called and returns expected result through the runner."""
        events = []
        run_resources = AgentRunResources(agent=tool_call_agent, deps=agent_deps, cancellation_token=CancellationToken())
        async for event in run_stateful_agent(run_resources, "hello"):
            events.append(event)

        # Find the tool result event and verify the MCP tool returned correctly
        tool_result_events = [e for e in events if isinstance(e, FunctionToolResultEvent)]
        assert len(tool_result_events) == 1, "Expected exactly one tool result event"

        result_event = tool_result_events[0]
        assert result_event.part.tool_name == self.MCP_TOOL_NAME
        assert result_event.part.content == self.MCP_EXPECTED_RETURN


class TestMCPConnectionError(_BaseRouteTest):
    """Test that MCP connection failures produce clear, actionable errors.
    
    When an MCP server is unreachable, the runner should raise MCPConnError with a
    helpful message rather than letting the cryptic RuntimeError propagate.
    """

    @pytest.fixture(autouse=True)
    def unreachable_mcp_setup(self):
        # Port 1 is privileged and guaranteed to have nothing listening.
        # Connection refused is immediate (no timeout wait).
        unreachable_toolset = MCPToolset("http://127.0.0.1:1/mcp")
        self._test_agent = Agent(
            FunctionModel(stream_function=_scripted_stream(FunctionModelTestAgent.COMPLETION_TEXT)),
            toolsets=[unreachable_toolset],
        )

    async def test_unreachable_mcp_server_raises_mcp_conn_error(self, agent_deps):
        """Unreachable MCP server produces clear MCPConnError, not cryptic RuntimeError."""
        run_resources = AgentRunResources(agent=self._test_agent, deps=agent_deps, cancellation_token=CancellationToken())
        with pytest.raises(MCPConnError, match="MCP server is unreachable"):
            async for _ in run_stateful_agent(run_resources, "hello"):
                pass


# ---------------------------------------------------------------------------
# Sequential tool execution tests (parallel tool call handling)
# ---------------------------------------------------------------------------

def _is_synthesized(part: ToolReturnPart) -> bool:
    return bool(part.metadata and part.metadata.get(SYNTHESIZED_TOOL_RETURN_METADATA_KEY))


class TestMemoryToolsThroughRunner(_BaseRouteTest, DBTestBase):
    """Test memory tools executing through run_stateful_agent.

    These tests verify that memory tools work correctly when run through our
    full runner infrastructure, including persist_messages. This matters because:
    1. agent.iter refactor will change persist mechanics
    2. Parallel tool calls must persist every real result, not synthesized stand-ins

    Parametrized for all memory tools, with both single and parallel calls.
    """
    
    @pytest.fixture
    async def agent_with_block(self, session, agent_record):
        """Create a memory block for the test agent to edit."""
        block = MemoryBlockRecord(
            agent_id=agent_record.id,
            label="notes",
            description="Test block",
            content="initial content\nline two\nline three",
            char_limit=10000,
            position=0,
        )
        session.add(block)
        await session.commit()
        return block
    
    # Common arg patterns for parametrization
    _LABEL = "notes"
    _INSERT_ARGS = {"label": _LABEL, "content": "inserted text", "after": "<end>"}
    _REPLACE_ARGS = {"label": _LABEL, "old_string": "line two", "new_string": "replaced line"}
    _READ_ARGS = {"label": _LABEL}

    @pytest.mark.parametrize("tool_name,args_list,expected_contents", [
        # Single calls (baseline — must always work)
        ("memory_insert", [_INSERT_ARGS], ["inserted text"]),
        ("memory_replace", [_REPLACE_ARGS], ["replaced line"]),
        ("memory_read", [_READ_ARGS], []),  # read-only, no content assertion
        # Parallel calls
        ("memory_insert",
         [{"label": _LABEL, "content": "first insert", "after": "<end>"},
          {"label": _LABEL, "content": "second insert", "after": "<end>"}],
         ["first insert", "second insert"]),
        ("memory_replace",
         [{"label": _LABEL, "old_string": "line two", "new_string": "replaced A"},
          {"label": _LABEL, "old_string": "line three", "new_string": "replaced B"}],
         ["replaced A", "replaced B"]),
    ])
    async def test_memory_tool_through_runner(
        self, agent_record, agent_with_block, tool_name, args_list, expected_contents
    ):
        """Memory tools execute correctly through run_stateful_agent.

        Single-call tests are the baseline — if these fail after agent.iter refactor,
        the persist mechanics broke something fundamental. Parallel calls must persist
        every real result and the final assistant response.
        """
        tool_calls = _delta_tool_calls(
            *[_ToolCallSpec(tool_name, call_id=f"call-{i}", args=args) for i, args in enumerate(args_list)]
        )
        stream_fn = _scripted_stream(tool_calls, FunctionModelTestAgent.COMPLETION_TEXT)
        agent = Agent(
            FunctionModel(stream_function=stream_fn),
            deps_type=AgentDeps,
            tools=[TOOL_REGISTRY[tool_name]],
        )

        deps = make_deps(self.test_engine, agent_record)
        run_resources = AgentRunResources(agent=agent, deps=deps, cancellation_token=CancellationToken())

        events = []
        async for event in run_stateful_agent(run_resources, f"call {tool_name}"):
            events.append(event)

        # Verify correct number of tool results
        tool_results = [e for e in events if isinstance(e, FunctionToolResultEvent)]
        assert len(tool_results) == len(args_list), \
            f"Expected {len(args_list)} tool result(s), got {len(tool_results)}"

        # Verify all expected content mutations happened
        if expected_contents:
            await self.session.refresh(agent_with_block)
            for expected in expected_contents:
                assert expected in agent_with_block.content, \
                    f"Expected '{expected}' in block content after {tool_name}"

        persisted = [
            m for call in self.mock_persist_messages.call_args_list
            for m in _persist_call_args(call)["messages"]
        ]
        persisted_calls = [
            p for m in persisted if isinstance(m, ModelResponse)
            for p in m.parts if isinstance(p, ToolCallPart)
        ]
        persisted_returns = [
            p for m in persisted if isinstance(m, ModelRequest)
            for p in m.parts if isinstance(p, ToolReturnPart)
        ]
        expected_ids = [f"call-{i}" for i in range(len(args_list))]
        assert [p.tool_call_id for p in persisted_calls] == expected_ids
        assert [p.tool_call_id for p in persisted_returns] == expected_ids
        assert not any(_is_synthesized(p) for p in persisted_returns)
        assert any(
            isinstance(m, ModelResponse)
            and any(isinstance(p, TextPart) and p.content == FunctionModelTestAgent.COMPLETION_TEXT for p in m.parts)
            for m in persisted
        ), "final assistant response must be persisted"


# ---------------------------------------------------------------------------
# Parallel tool calls — real persist_messages + DB round-trip
class TestParallelToolCalls(DBTestBase):
    """Parallel tool-call persistence against the real test DB.

    These tests deliberately do not inherit _BaseRouteTest: persist_messages,
    repair_messages, load_messages, and deserialize_messages all run for real,
    so synthetic-return regressions and lost final responses are visible.
    """

    SLOW_CALL = _ToolCallSpec(name="call_slow", call_id="id_slow")
    FAST_CALL = _ToolCallSpec(name="call_fast", call_id="id_fast")
    SLOW_RESULT = "slow-result"
    FAST_RESULT = "fast-result"

    @pytest.fixture(autouse=True)
    def _setup(self, agent_record, test_engine):
        self.agent_record = agent_record
        self.deps = make_deps(test_engine, agent_record)
        self.cancellation_token: CancellationToken | None = None  # Set per-run in _run()

    def _make_slow_fast_agent(self) -> tuple[Agent[AgentDeps, str], asyncio.Event, asyncio.Event, asyncio.Event]:
        """Build a 2-tool agent where call_fast waits for call_slow to start, then finishes first.

        Returns (agent, release_slow, slow_cancelled, slow_completed).
        """
        slow_started = asyncio.Event()
        release_slow = asyncio.Event()
        slow_cancelled = asyncio.Event()
        slow_completed = asyncio.Event()

        async def call_slow() -> str:
            slow_started.set()
            try:
                await release_slow.wait()
            except asyncio.CancelledError:
                slow_cancelled.set()
                raise
            slow_completed.set()
            return self.SLOW_RESULT

        async def call_fast() -> str:
            await slow_started.wait()
            return self.FAST_RESULT

        agent = Agent(
            FunctionModel(stream_function=_scripted_stream(
                _delta_tool_calls(self.SLOW_CALL, self.FAST_CALL),
                FunctionModelTestAgent.COMPLETION_TEXT,
            )),
            deps_type=AgentDeps,
            tools=[call_slow, call_fast],
        )
        return agent, release_slow, slow_cancelled, slow_completed

    async def _run(self, agent, on_event=None) -> list:
        self.cancellation_token = CancellationToken()
        run_resources = AgentRunResources(agent=agent, deps=self.deps, cancellation_token=self.cancellation_token)
        events = []
        async for event in run_stateful_agent(run_resources, "go"):
            events.append(event)
            if on_event is not None:
                on_event(event)
        return events

    async def _persisted(self) -> list[ModelMessage]:
        async with self.deps.read_scope() as session:
            records = await load_messages(session, self.agent_record.id)
        return deserialize_messages(records)

    @staticmethod
    def _user_request() -> ModelRequest:
        return ModelRequest(parts=[UserPromptPart(content=add_timestamp_prefix("go"))])

    @staticmethod
    def _completion_response() -> ModelResponse:
        return ModelResponse(parts=[TextPart(content=FunctionModelTestAgent.COMPLETION_TEXT)])

    async def test_out_of_order_parallel_results_persist_in_emission_order(self):
        """Fast sibling finishes first; DB still gets both real returns in emission order."""
        agent, release_slow, _, _ = self._make_slow_fast_agent()
        result_order = []

        def on_event(event) -> None:
            if isinstance(event, FunctionToolResultEvent):
                result_order.append(event.part.tool_call_id)
                if event.part.tool_call_id == self.FAST_CALL.call_id:
                    release_slow.set()

        await self._run(agent, on_event)

        assert result_order == [self.FAST_CALL.call_id, self.SLOW_CALL.call_id]
        assert_ModelMessage_list_eq(await self._persisted(), [
            self._user_request(),
            ModelResponse(parts=[self.SLOW_CALL.to_call_part(), self.FAST_CALL.to_call_part()]),
            ModelRequest(parts=[
                self.SLOW_CALL.to_return_part(self.SLOW_RESULT),
                self.FAST_CALL.to_return_part(self.FAST_RESULT),
            ]),
            self._completion_response(),
        ])

    async def test_model_retry_sibling_persists_retried_tool_return(self):
        """A ModelRetry sibling's real ToolReturnPart(outcome='retried') survives; the retry then completes."""
        ok_call = _ToolCallSpec(name="call_ok", call_id="id_ok")
        retry_call_1 = _ToolCallSpec(name="call_retry", call_id="id_retry_1")
        retry_call_2 = _ToolCallSpec(name="call_retry", call_id="id_retry_2")
        ok_result = "ok-result"
        retry_message = "try again"
        retry_result = "retry-success"
        attempts = 0

        async def call_ok() -> str:
            return ok_result

        async def call_retry() -> str:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ModelRetry(retry_message)
            return retry_result

        agent = Agent(
            FunctionModel(stream_function=_scripted_stream(
                _delta_tool_calls(ok_call, retry_call_1),
                _delta_tool_calls(retry_call_2),
                FunctionModelTestAgent.COMPLETION_TEXT,
            )),
            deps_type=AgentDeps,
            tools=[call_ok, call_retry],
        )

        await self._run(agent)

        assert attempts == 2
        assert_ModelMessage_list_eq(await self._persisted(), [
            self._user_request(),
            ModelResponse(parts=[ok_call.to_call_part(), retry_call_1.to_call_part()]),
            ModelRequest(parts=[
                ok_call.to_return_part(ok_result),
                ToolReturnPart(
                    tool_name=retry_call_1.name,
                    content=retry_message,
                    tool_call_id=retry_call_1.call_id,
                    outcome="retried",
                ),
            ]),
            ModelResponse(parts=[retry_call_2.to_call_part()]),
            ModelRequest(parts=[retry_call_2.to_return_part(retry_result)]),
            self._completion_response(),
        ])

    async def test_trailing_text_after_tool_call_persists_real_result(self):
        """[ToolCallPart, TextPart] must not trigger premature persistence/synthesis."""
        tool_call = _ToolCallSpec(name="call_tool", call_id="id_1")
        tool_result = "real-result"
        trailing_text = "trailing text"

        async def call_tool() -> str:
            return tool_result

        agent = Agent(
            FunctionModel(stream_function=_scripted_stream(
                [_delta_tool_calls(tool_call), trailing_text],
                FunctionModelTestAgent.COMPLETION_TEXT,
            )),
            deps_type=AgentDeps,
            tools=[call_tool],
        )

        await self._run(agent)

        assert_ModelMessage_list_eq(await self._persisted(), [
            self._user_request(),
            ModelResponse(parts=[tool_call.to_call_part(), TextPart(content=trailing_text)]),
            ModelRequest(parts=[tool_call.to_return_part(tool_result)]),
            self._completion_response(),
        ])

    async def test_mid_batch_cancel_persists_completed_and_synthetic_sibling(self):
        """Cancel after the fast sibling: real fast return + synthetic slow stand-in + notice."""
        agent, release_slow, slow_cancelled, slow_completed = self._make_slow_fast_agent()

        def on_event(event) -> None:
            if isinstance(event, FunctionToolResultEvent) and event.part.tool_call_id == self.FAST_CALL.call_id:
                assert self.cancellation_token is not None
                self.cancellation_token.cancel()

        try:
            await self._run(agent, on_event)
            assert not slow_completed.is_set()
            assert slow_cancelled.is_set()
        finally:
            release_slow.set()

        assert_ModelMessage_list_eq(await self._persisted(), [
            self._user_request(),
            ModelResponse(parts=[self.SLOW_CALL.to_call_part(), self.FAST_CALL.to_call_part()]),
            ModelRequest(parts=[
                self.FAST_CALL.to_return_part(self.FAST_RESULT),
                self.SLOW_CALL.to_return_part(
                    INTERRUPTED_TOOL_RETURN_CONTENT,
                    metadata={SYNTHESIZED_TOOL_RETURN_METADATA_KEY: True},
                    outcome="interrupted",
                ),
            ]),
            ModelRequest(parts=[
                UserPromptPart(content=format_system_alert("Turn cancelled by user.")),
            ]),
        ])

    async def test_compaction_waits_for_complete_parallel_batch(self):
        """Compaction fires only after the whole batch is persisted, never mid-batch."""
        agent, release_slow, _, _ = self._make_slow_fast_agent()
        captured_at_compact: list[ModelMessage] = []
        compact_counts_at_results = []

        async def _capture_compact(_deps: AgentDeps) -> None:
            captured_at_compact.extend(await self._persisted())

        def on_event(event) -> None:
            if isinstance(event, FunctionToolResultEvent):
                compact_counts_at_results.append((event.part.tool_call_id, mock_compact.call_count))
                if event.part.tool_call_id == self.FAST_CALL.call_id:
                    release_slow.set()

        with (
            patch("agent.runner.compact", new_callable=AsyncMock, side_effect=_capture_compact) as mock_compact,
            patch("agent.runner.is_compaction_needed", side_effect=lambda *_: mock_compact.call_count == 0),
        ):
            await self._run(agent, on_event)

        assert compact_counts_at_results == [(self.FAST_CALL.call_id, 0), (self.SLOW_CALL.call_id, 0)]
        mock_compact.assert_called_once()
        assert_ModelMessage_list_eq(captured_at_compact, [
            self._user_request(),
            ModelResponse(parts=[self.SLOW_CALL.to_call_part(), self.FAST_CALL.to_call_part()]),
            ModelRequest(parts=[
                self.SLOW_CALL.to_return_part(self.SLOW_RESULT),
                self.FAST_CALL.to_return_part(self.FAST_RESULT),
            ]),
        ])
