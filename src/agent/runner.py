# ASSUMPTION: we always start fresh runs via run_stream_events(user_prompt=...) — we never use
# pydantic-ai's native run resumption (suspended runs / durable execution). That mechanism reads
# the system prompt from ModelRequest.instructions in stored history rather than the agent callback
# (_agent_graph.py: _get_history_instructions). Since persist_messages strips instructions before
# storing, a resumed run would receive instructions=None and lose its system prompt.
# If we ever adopt pydantic-ai's resume mechanism, stripping must be revisited first.

import httpx
import logging
from collections.abc import Sequence
from typing import AsyncGenerator, TYPE_CHECKING

from pydantic_ai import Agent, AgentRunResultEvent, capture_run_messages
from pydantic_ai.usage import UsageLimits
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
    ToolResultEvent,
    UserPromptPart,
)
from agent.compaction import compact, is_compaction_needed
from agent.timestamping import add_timestamp_prefix
from agent.deps import AgentDeps
from agent.types import AgentAppState, AgentOutput, MCPConnError
from messages.messages import deserialize_messages, format_system_alert, load_messages, persist_messages

if TYPE_CHECKING:
    from pydantic_ai.toolsets import AbstractToolset

logger = logging.getLogger(__name__)

# pydantic-ai's default request_limit is 50, which proved too low for tool-heavy autonomous
# sessions. 100 gives headroom while still catching genuinely runaway agents.
# Per-agent configurability (like AgentConfig.retries) is the natural extension if 100 ever proves tight.
_REQUEST_LIMIT = 100

COMPACTION_RESUME_NOTICE = format_system_alert("Compaction complete, resuming run. Oldest context was trimmed to stay within limits. This notice does not mark the trim boundary, there are messages prior to this alert which were retained.\n" \
                                               "Your system prompt has been recompiled. Any memory edits up to this notice are now reflected in your core memory blocks.\n"
                                               "No action is required on your part, you can continue where you left off.", tags_on_newline=True)


def _count_adjacent_message_merges(messages: list) -> int:
    """Count adjacent message pairs that pydantic-ai will merge into one.

    pydantic-ai merges consecutive same-type messages in message_history, which
    reduces the effective list length and shifts indices in the captured messages
    list. Returns the total count of merges (i.e., how many messages will
    "disappear" due to merging).

    ModelRequest merge condition: instructions are compatible (neither has
    instructions, or they match). Adjacent requests with differing instructions
    are left separate.

    ModelResponse merge condition: both messages have no provider metadata
    (provider_response_id, provider_name, model_name all None). Responses from
    real API calls carry this metadata and are never merged.
    """
    def _request_will_merge(a: ModelRequest, b: ModelRequest) -> bool:
        return (not a.instructions or not b.instructions or a.instructions == b.instructions)

    def _response_will_merge(a: ModelResponse, b: ModelResponse) -> bool:
        return (a.provider_response_id is None and a.provider_name is None and a.model_name is None
                and b.provider_response_id is None and b.provider_name is None and b.model_name is None)

    count = 0
    for i in range(len(messages) - 1):
        a, b = messages[i], messages[i + 1]
        if isinstance(a, ModelRequest) and isinstance(b, ModelRequest) and _request_will_merge(a, b):
            count += 1
        elif isinstance(a, ModelResponse) and isinstance(b, ModelResponse) and _response_will_merge(a, b):
            count += 1
    return count


def _tool_call_ids(message: ModelMessage) -> list[str]:
    """Return the function tool call ids in a ModelResponse, in emission order."""
    if isinstance(message, ModelResponse):
        return [part.tool_call_id for part in message.parts if isinstance(part, ToolCallPart)]
    return []


class _PendingToolBatch:
    """Collects a model response's tool results until the whole batch is ready to persist.

    pydantic-ai emits one FunctionToolResultEvent per call as each finishes, but only
    appends the combined ModelRequest of results to captured history after the whole
    batch completes. Persisting per event lets repair_messages synthesize stand-ins for
    siblings that are still running, and those stand-ins then displace the real results.

    Removal triggers (see runner_refactor_implementation_plan.md):
    - `collect_partial_for_cancel`: removable after Stage 1 replaces cooperative cancel
      with pydantic-ai's CancellationToken (RunCancelled.new_messages() carries the
      partial interrupted ModelRequest directly).
    - Entire class (and `_tool_call_ids`): removable once Stage 2 switches checkpointing
      to stream.new_messages() at PartStartEvent + terminal handlers AND Stage 3 replaces
      mid-turn ToolResultEvent compaction with agentic compaction — at that point every
      checkpoint runs after pydantic-ai has already assembled the combined ModelRequest.
    """

    def __init__(self) -> None:
        self._results: dict[str, ToolReturnPart | RetryPromptPart] = {}

    def record(self, event: AgentStreamEvent | AgentRunResultEvent[AgentOutput]) -> None:
        if isinstance(event, FunctionToolResultEvent) and isinstance(event.part, (ToolReturnPart, RetryPromptPart)):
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

    def collect_partial_for_cancel(self, unpersisted: list[ModelMessage]) -> list[ModelMessage]:
        """Persist completed results before a cancel, leaving siblings for repair to close out."""
        if not unpersisted:
            return []
        completed = self._ordered_results(_tool_call_ids(unpersisted[-1]))
        if not completed:
            return []
        self._results.clear()
        return [*unpersisted, ModelRequest(parts=completed)]


async def _persist_cancel_notice(
    deps: AgentDeps,
    toolsets: "Sequence[AbstractToolset[AgentDeps]]",
) -> None:
    cancel_notice = ModelRequest(parts=[UserPromptPart(
        content=format_system_alert("Turn cancelled by user.")
    )])
    await persist_messages(deps=deps, messages=[cancel_notice], toolsets=toolsets)


async def run_stateful_agent(agent: Agent[AgentDeps, AgentOutput],
                             deps: AgentDeps,
                             agent_app_state: AgentAppState,
                             user_prompt: str) -> AsyncGenerator[AgentStreamEvent | AgentRunResultEvent[AgentOutput], None]:
    """
    The core loop that drives the Pydantic AI agent, persists messages, handles cancellation, handles compaction.
    
    Yields raw AgentEvent objects from pydantic_ai.Agent.run_stream_events(). The caller is responsible for
    converting these to ServerSentEvent format if needed (typically via map_to_sse in the API layer).
    
    Mid-turn compaction: If context exceeds the compaction threshold during a turn, we compact and automatically
    resume with a fresh run. The original user_prompt is replaced with a resume notice on subsequent iterations.
    NOTE: TEMPORARY STAND IN PRIOR TO AGENTIC COMPACTION
    
    TODO: This function is currently tested through the handle_message route. We should consider moving the bulk of that
    testing into unit testing of this function

    TODO: Convert to agent.iter instead of agent.run_stream_events. Many benefits including getting rid of the funny capture_run_messages
    Also would allows us to consider switching to RunContext.tool_manager for capturing tool scheams which may be cleaner.
    agent.iter exposes a RunContext at this level I believe.
    """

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
        
        # pydantic-ai merges adjacent same-type messages, which shifts indices in the captured messages list
        merge_adjustment = _count_adjacent_message_merges(message_history)
        # Track where new messages start for persistence; adjust for merges pydantic-ai will perform
        new_message_idx = len(message_history) - merge_adjustment

        with capture_run_messages() as messages:
            try:
                # Pass compiled_system_prompt per-run as a static string (dynamic=False) so
                # Anthropic/OpenRouter prompt caching places a breakpoint on the system prompt,
                # while still picking up the freshly compiled prompt after mid-turn compaction.
                async with agent.run_stream_events(user_prompt=user_prompt,
                                                    instructions=deps.agent_record.compiled_system_prompt,
                                                    message_history=message_history,
                                                    deps=deps,
                                                    usage_limits=UsageLimits(request_limit=_REQUEST_LIMIT)) as stream:
                    last_total_tokens_value = None

                    async for event in stream:
                        yield event

                        pending_batch.record(event)
                        unpersisted = messages[new_message_idx:]
                        messages_to_persist, in_incomplete_batch = pending_batch.collect_ready(unpersisted)

                        if messages_to_persist:
                            total_tokens = await persist_messages(deps=deps, messages=messages_to_persist, toolsets=agent.toolsets)
                            new_message_idx += len(messages_to_persist)
                            if total_tokens is not None:
                                last_total_tokens_value = total_tokens

                        if agent_app_state.cancel_requested.is_set():
                            if in_incomplete_batch:
                                partial = pending_batch.collect_partial_for_cancel(unpersisted)
                                if partial:
                                    await persist_messages(deps=deps, messages=partial, toolsets=agent.toolsets)
                            await _persist_cancel_notice(deps, agent.toolsets)
                            return

                        # TODO: cancellation is cooperative and only serviced between yielded
                        # events. While we're parked in stream.__anext__() awaiting the model's
                        # HTTP response (e.g. a provider that hangs before its first byte), no
                        # events arrive, so a cancel request sits ignored until the next event —
                        # bounded by the ModelSettings inter-chunk timeout (180s) but still
                        # minutes. The user should be able to stop a hung request promptly.
                        # (Candidates floated in discussion, not a decision: racing
                        # __anext__() against the cancel event, or true task cancellation.)

                        # Mid-turn compaction check (after cancel — cancel supersedes compaction).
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
            except RuntimeError as e:
                if isinstance(e.__cause__, httpx.ConnectError):
                    raise MCPConnError(
                        "At least 1 attached MCP server is unreachable — check status of attached MCP servers."
                    ) from e
                raise
