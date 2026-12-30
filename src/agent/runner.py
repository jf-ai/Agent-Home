# ASSUMPTION: we always start fresh runs via run_stream_events(user_prompt=...) — we never use
# pydantic-ai's native run resumption (suspended runs / durable execution). That mechanism reads
# the system prompt from ModelRequest.instructions in stored history rather than the agent callback
# (_agent_graph.py: _get_history_instructions). Since persist_messages strips instructions before
# storing, a resumed run would receive instructions=None and lose its system prompt.
# If we ever adopt pydantic-ai's resume mechanism, stripping must be revisited first.

import httpx
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import AsyncGenerator

from pydantic_ai import Agent, AgentRunResultEvent, CancellationToken, RunCancelled
from pydantic_ai.usage import UsageLimits
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    PartStartEvent,
    ToolCallPart,
    ToolReturnPart,
    ToolResultEvent,
    UserPromptPart,
)
from agent.compaction import compact, is_compaction_needed
from agent.timestamping import add_timestamp_prefix
from agent.deps import AgentDeps
from agent.types import AgentOutput, MCPConnError
from messages.messages import deserialize_messages, format_system_alert, load_messages, persist_messages

logger = logging.getLogger(__name__)

# pydantic-ai's default request_limit is 50, which proved too low for tool-heavy autonomous
# sessions. 100 gives headroom while still catching genuinely runaway agents.
# Per-agent configurability (like AgentConfig.retries) is the natural extension if 100 ever proves tight.
_REQUEST_LIMIT = 100

COMPACTION_RESUME_NOTICE = format_system_alert("Compaction complete, resuming run. Oldest context was trimmed to stay within limits. This notice does not mark the trim boundary, there are messages prior to this alert which were retained.\n" \
                                               "Your system prompt has been recompiled. Any memory edits up to this notice are now reflected in your core memory blocks.\n"
                                               "No action is required on your part, you can continue where you left off.", tags_on_newline=True)


@dataclass(frozen=True)
class AgentRunResources:
    """Bundle of resources needed to execute an agent run.

    Yielded by build_run_resources() and passed to run_stateful_agent(). Lives in
    runner.py (not factory.py or types.py) so factory → runner dependency points
    cleanly with zero circular imports.

    All fields are required with no defaults — callers can't accidentally mint an
    unattached token or omit dependencies.
    """
    agent: Agent[AgentDeps, AgentOutput]
    deps: AgentDeps
    cancellation_token: CancellationToken


def _tool_call_ids(message: ModelMessage) -> list[str]:
    """Return the function tool call ids in a ModelResponse, in emission order."""
    if isinstance(message, ModelResponse):
        return [part.tool_call_id for part in message.parts if isinstance(part, ToolCallPart)]
    return []


class _PendingToolBatch:
    """Collects a model response's tool results until the whole batch is ready to persist.

    pydantic-ai emits one FunctionToolResultEvent per call as each finishes, but only
    appends the combined ModelRequest of results to stream.new_messages() after the whole
    batch completes. Persisting per event lets repair_messages synthesize stand-ins for
    siblings that are still running, and those stand-ins then displace the real results.

    Removal trigger (see runner_refactor_implementation_plan.md):
    - Entire class (and `_tool_call_ids`): removable once Stage 3 replaces mid-turn
      ToolResultEvent compaction with agentic compaction — at that point every
      checkpoint runs after pydantic-ai has already assembled the combined ModelRequest.
    """

    def __init__(self) -> None:
        self._results: dict[str, ToolReturnPart] = {}

    def record(self, event: AgentStreamEvent | AgentRunResultEvent[AgentOutput]) -> None:
        if isinstance(event, FunctionToolResultEvent) and isinstance(event.part, ToolReturnPart):
            self._results[event.part.tool_call_id] = event.part

    def _ordered_results(self, expected_ids: list[str]) -> list[ModelRequestPart]:
        """Completed results in the model's emission order, omitting unfinished calls."""
        results: list[ModelRequestPart] = [
            self._results[call_id] for call_id in expected_ids if call_id in self._results
        ]
        return results

    def collect_ready(self, unpersisted: list[ModelMessage]) -> tuple[list[ModelMessage], bool]:
        """Return (messages to persist, whether a tool batch is still incomplete)."""
        if not unpersisted:
            return [], False

        # If model is waiting on a tool response(s), the last unpersisted msg is necessarily
        # the associated tool call(s).
        expected_ids = _tool_call_ids(unpersisted[-1])
        # One reason we can hit this case is if all the returns came in and were collected
        # by pyd AI into a ModelRequest already (no calls to extract IDs from)
        if not expected_ids:
            self._results.clear()
            return unpersisted, False

        if all(call_id in self._results for call_id in expected_ids):
            results = self._ordered_results(expected_ids)
            self._results.clear()
            return [*unpersisted, ModelRequest(parts=results)], False

        return [], True


async def _persist_cancel_tail_and_notice(
    run_resources: AgentRunResources,
    new_messages: Sequence[ModelMessage],
    persisted_cursor: int,
) -> None:
    """Persist any unpersisted messages and the cancel notice in a single call after RunCancelled."""
    cancel_notice = ModelRequest(parts=[UserPromptPart(
        content=format_system_alert("Turn cancelled by user.")
    )])
    await persist_messages(
        deps=run_resources.deps,
        messages=[*new_messages[persisted_cursor:], cancel_notice],
        toolsets=run_resources.agent.toolsets,
    )


async def run_stateful_agent(
    run_resources: AgentRunResources,
    user_prompt: str,
) -> AsyncGenerator[AgentStreamEvent | AgentRunResultEvent[AgentOutput], None]:
    """
    The core loop that drives the Pydantic AI agent, persists messages, handles cancellation, handles compaction.
    
    Yields raw AgentEvent objects from pydantic_ai.Agent.run_stream_events(). The caller is responsible for
    converting these to ServerSentEvent format if needed (typically via map_to_sse in the API layer).
    
    Cancellation: CancellationToken is passed to run_stream_events(), which cancels the background task
    at its next await — responsive even during long tool calls or stream lulls. RunCancelled is caught
    and tail-persisted cleanly.

    Mid-turn compaction: If context exceeds the compaction threshold during a turn, we compact and automatically
    resume with a fresh run. The original user_prompt is replaced with a resume notice on subsequent iterations.
    NOTE: TEMPORARY STAND IN PRIOR TO AGENTIC COMPACTION
    
    TODO: This function is currently testing for this function through the handle_message route. We should consider moving some of that
    testing into unit testing of this function, or just up to full on e2e level.
    """
    agent = run_resources.agent
    deps = run_resources.deps
    cancellation_token = run_resources.cancellation_token

    # Agents have no clock — anchor every inbound user message with a wall-clock
    # timestamp (agents otherwise fabricate times in memory entries). Compaction
    # resume notices below are system alerts and intentionally unstamped.
    user_prompt = add_timestamp_prefix(user_prompt)

    interrupted_by_compaction = True
    while interrupted_by_compaction:
        interrupted_by_compaction = False
        pending_batch = _PendingToolBatch()

        async with deps.read_scope() as session:
            records = await load_messages(session, deps.agent_record.id, start_seq_id=deps.agent_record.context_window_start)
        message_history = deserialize_messages(records)

        # 0-based cursor into stream.new_messages() for incremental persistence
        persisted_cursor = 0

        try:
            # Pass compiled_system_prompt per-run as a static string (dynamic=False) so
            # Anthropic/OpenRouter prompt caching places a breakpoint on the system prompt,
            # while still picking up the freshly compiled prompt after mid-turn compaction.
            async with agent.run_stream_events(
                user_prompt=user_prompt,
                instructions=deps.agent_record.compiled_system_prompt,
                message_history=message_history,
                deps=deps,
                usage_limits=UsageLimits(request_limit=_REQUEST_LIMIT),
                cancellation_token=cancellation_token,
            ) as stream:
                last_total_tokens_value = None

                async for event in stream:
                    yield event

                    pending_batch.record(event)

                    # Checkpoint only on events where ModelRequest.parts is finalized (2.85.0
                    # immutability boundary). PartStartEvent fires after _apply_before_model_request
                    # mutations; ToolResultEvent needed for mid-turn compaction + _PendingToolBatch;
                    # AgentRunResultEvent catches final ModelResponse.
                    in_incomplete_batch = False
                    if isinstance(event, (PartStartEvent, ToolResultEvent, AgentRunResultEvent)):
                        unpersisted = stream.new_messages()[persisted_cursor:]
                        messages_to_persist, in_incomplete_batch = pending_batch.collect_ready(unpersisted)

                        if messages_to_persist:
                            total_tokens = await persist_messages(deps=deps, messages=messages_to_persist, toolsets=agent.toolsets)
                            persisted_cursor += len(messages_to_persist)
                            if total_tokens is not None:
                                last_total_tokens_value = total_tokens

                    # Mid-turn compaction check.
                    # A ToolResultEvent is only a clean boundary once every call in its
                    # response has a result; AgentRunResultEvent always is.
                    is_clean_boundary = isinstance(event, AgentRunResultEvent) or (
                        isinstance(event, ToolResultEvent) and not in_incomplete_batch
                    )
                    if is_clean_boundary and is_compaction_needed(last_total_tokens_value, deps.agent_record.agent_config):
                        await compact(deps)

                        if not isinstance(event, AgentRunResultEvent):
                            # agent wasn't finished, restart them with a fresh run.
                            user_prompt = COMPACTION_RESUME_NOTICE
                            interrupted_by_compaction = True
                            break

        except RunCancelled as e:
            # CancellationToken cancelled — persist tail and exit. pydantic-ai aborts before
            # model entry if token is already cancelled, so this handles mid-run AND pre-run cancel.
            # Edge case: if cancel arrives before Run 1 enters ModelRequestNode, user_prompt isn't
            # in e.new_messages() yet — only the cancel notice gets persisted. Accepted tradeoff.
            await _persist_cancel_tail_and_notice(run_resources, e.new_messages(), persisted_cursor)
            return

        except RuntimeError as e:
            if isinstance(e.__cause__, httpx.ConnectError):
                raise MCPConnError(
                    "At least 1 attached MCP server is unreachable — check status of attached MCP servers."
                ) from e
            raise
        # TODO: Can we catch exceptions originating from pydantic AI and similar and do the e.new_messages partial persistence?
        # Cancellation dynamics are now very nice but lots of exceptions which interrupt a message result in that content being
        # lost, where we could have probably done a partial persist. The goal admittedly is to not be throwing unexpected exceptions
        # though so maybe not worth the effort or risk