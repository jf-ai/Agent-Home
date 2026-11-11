"""
Agent factory and dependency management — Section 3.1

Provides per-request AgentFactory for acquiring agent locks, loading deps, and building agents.

TODO: Consider the StatefulAgent class pattern, which would significantly shake the AgentFactory up
StatefulAgent Pattern:
  - Facade class owning a private pydantic-ai agent + member objects (MemorySystem, AgentRunner, etc.)
  - "One object = one agent" — easier to reason about than scattered free functions + deps
  - Related: ReadOnlyStatefulAgent for read-only routes (get_blocks, etc.) — no AgentRunner, read-only DB connection
  - Could own lifespan. Lock acquisition/release and such. AgentFactory could then be an object which only exists long enough to construct a StatefulAgent, or could just be a free function
"""
import logging
from collections.abc import Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import AsyncIterator, cast

from pydantic_ai import Agent, CancellationToken
from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.models import infer_model
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings, OpenRouterProviderConfig
from pydantic_ai.providers.openrouter import OpenRouterModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness.tool_output_limits import (
    Band,
    LocalFileOverflowStore,
    Spill,
    ToolOutputLimits,
    Truncate,
    indented_json,
)
from sqlalchemy.ext.asyncio import AsyncEngine

from app_config import get_app_config
from agent.compaction_warner import CompactionWarner
from agent.deps import AgentDeps, build_deps
from agent.runner import AgentRunResources
from agent.timestamping import ToolReturnTimestamper
from agent.types import AgentAppState, AgentConfig, AgentOutput
from agent.tools import get_tools_for_agent
from db.connection import ReadOnlyEngine


LOCK_TIMEOUT_FAST: int = 2
_MCP_FILESYSTEM_URL = "http://host.docker.internal:8080/mcp"
# Per-request read timeout for the filesystem MCP server. Must exceed fs_proxy's
# 600 s foreground Bash cap (pydantic-ai's 300 s default cut long commands off).
_MCP_FILESYSTEM_READ_TIMEOUT_SECONDS: float = 660
# A failed command (non-zero exit) comes back from Claude Code as isError. pydantic-ai's default,
# 'retry', turns that into ModelRetry: it adds "Fix the errors and try again." and spends the tool's
# retry budget, so a few failing commands in a row kill the run. 'failed' returns it as an ordinary
# failed tool result; the request limit still bounds runaway loops.
_MCP_FILESYSTEM_TOOL_ERROR_BEHAVIOR = "failed"

logger = logging.getLogger(__name__)


def _openrouter_upstream_provider(model_name: str) -> str:
    """Return the upstream provider prefix from an OpenRouter model name.

    Handles both standard names ('anthropic/claude-opus-4.5') and OpenRouter's latest-model
    aliases ('~anthropic/claude-sonnet-latest'), matching OpenRouterProvider.model_profile.
    """
    return model_name.removeprefix("~").split("/", 1)[0]


def _build_model_settings(config: AgentConfig) -> ModelSettings:
    """Return provider-appropriate ModelSettings for the given agent config.

    Uses infer_model() to resolve the provider type, then dispatches on
    AnthropicModel for Anthropic-specific settings and OpenRouterModel for
    OpenRouter routing preferences and explicit prompt-caching flags. All other
    providers receive base ModelSettings with the unified 'thinking' field, which
    pydantic-ai maps to each provider's native reasoning parameter.

    max_tokens (36864) bounds output for all providers, capping degenerate
    generation (provider glitch with no stop token) instead of running away,
    while exceeding every thinking level's budget (Anthropic requires
    max_tokens > budget_tokens).
    """
    m = infer_model(config.model_name)

    # Common settings for all providers. 'thinking' is the unified field pydantic-ai
    # maps to each provider's native reasoning parameter — including Anthropic, whose
    # model class translates it to a thinking budget when no anthropic_thinking is set.
    # max_tokens bounds output generation for all providers — without it, a degenerate
    # generation (e.g. a provider glitch that stops emitting stop tokens) runs unbounded.
    # 36864 = xhigh budget (32768) + 4096 answer room, mirroring pydantic-ai's own
    # min-room-after-thinking-budget logic; Anthropic requires max_tokens > budget.
    # timeout (180s) caps how long pydantic-ai waits between HTTP chunks — pydantic-ai's
    # default is 600s. For streaming responses this is an inter-chunk timeout, not a total
    # run length: thinking deltas and content tokens stream continuously, resetting the
    # clock, so 180s of silence means a genuine hang, not a slow run (e.g. an OpenRouter
    # provider that accepted the request and never sends a byte).
    settings = ModelSettings(
        thinking=config.thinking_mode,
        max_tokens=36864,
        timeout=180,
    )

    if isinstance(m, AnthropicModel):
        return _build_anthropic_settings(settings)
    if isinstance(m, OpenRouterModel):
        return _build_openrouter_settings(settings, config, m)
    return settings


def _build_anthropic_settings(settings: ModelSettings) -> AnthropicModelSettings:
    """Return Anthropic settings with prompt caching enabled, preserving `settings`."""
    # No thinking special-case needed: the common 'thinking' setting covers
    # Anthropic natively (pydantic-ai maps it to the model's thinking config).
    return AnthropicModelSettings(
        **settings,
        anthropic_cache_instructions=True,
        anthropic_cache_tool_definitions=True,
        anthropic_cache_messages=True,
    )


def _build_openrouter_settings(
    settings: ModelSettings, config: AgentConfig, model: OpenRouterModel
) -> OpenRouterModelSettings:
    """Return OpenRouter routing/cache settings, preserving `settings`."""
    # Per-model provider routing from config.toml. Models not listed use OR's default
    # routing (cost-optimised by effective price).
    provider_config: OpenRouterProviderConfig = (
        get_app_config().per_model_routing_settings.get(config.model_name, OpenRouterProviderConfig())
    )
    or_settings = OpenRouterModelSettings(
        **settings,
        openrouter_provider=provider_config,
        openrouter_usage={"include": True},
    )
    # Explicit cache_control is opt-in only for providers that require it.
    # - Google/Gemini is intentionally excluded: Agent Home targets Gemini 2.5+, where
    #   OpenRouter implicit caching is free (0.25x reads), whereas explicit cache_control
    #   incurs a 5m storage write fee on every turn (only the last breakpoint is used).
    # - Qwen enables explicit caching across the vendor prefix rather than maintaining a
    #   per-model allowlist: OpenRouter documents explicit caching for current Alibaba Qwen
    #   models and accepts/ignores cache_control harmlessly on unsupported snapshot endpoints.
    upstream = _openrouter_upstream_provider(model.model_name)
    if upstream == "anthropic":
        or_settings["openrouter_cache_instructions"] = True
        or_settings["openrouter_cache_tool_definitions"] = True
        or_settings["openrouter_cache_messages"] = True
    elif upstream == "qwen":
        or_settings["openrouter_cache_instructions"] = True
        or_settings["openrouter_cache_messages"] = True
    return or_settings


def _apply_openrouter_workarounds(model: OpenRouterModel) -> None:
    """Apply temporary profile workarounds for OpenRouter upstream quirks."""
    # OpenRouter 404s a model whose endpoints are all unmarked for strict tool support
    # once any tool definition carries strict:true — and pydantic-ai auto-sets strict on
    # tool schemas it finds strict-compatible. Most of glm-5.4's endpoints are currently
    # unmarked, so stop strict reaching the wire for it; pydantic-ai still validates tool
    # arguments itself either way.
    # TODO(strict-endpoints): remove once the target providers are marked strict-compatible.
    if "glm-5.4" in model.model_name:
        model.profile["openai_supports_strict_tool_definition"] = False

    # pydantic-ai 2.54.0 only enables openrouter_supports_cache_control for
    # ('anthropic', 'google'), omitting Alibaba Qwen even though OpenRouter documents
    # Anthropic-style ephemeral cache_control for Qwen models (and ignores it harmlessly
    # on unsupported snapshot endpoints). Explicitly pin ttl/tool_cache False so the wire
    # emits {'type': 'ephemeral'} on system and message blocks only, matching OpenRouter's spec.
    # TODO(qwen-cache-profile): remove once pydantic-ai supports Alibaba Qwen cache_control natively.
    if _openrouter_upstream_provider(model.model_name) == "qwen":
        profile = cast(OpenRouterModelProfile, model.profile)
        profile["openrouter_supports_cache_control"] = True
        profile["openrouter_supports_cache_ttl"] = False
        profile["openrouter_supports_tool_cache"] = False


def _construct_toolsets(toolset_names: Sequence[str]) -> list:
    """Construct toolset instances from a sequence of toolset names.

    Maps toolset names to their constructors and builds instances.

    Args:
        toolset_names: Toolset identifiers (e.g., ("mcp_filesystem",))

    Returns:
        List of constructed toolset instances ready for Agent consumption.
    """
    # TODO: Consider module-level instances for connection reuse
    toolsets = []
    for name in toolset_names:
        if name == "mcp_filesystem":
            toolsets.append(MCPToolset(
                _MCP_FILESYSTEM_URL,
                read_timeout=_MCP_FILESYSTEM_READ_TIMEOUT_SECONDS,
                tool_error_behavior=_MCP_FILESYSTEM_TOOL_ERROR_BEHAVIOR,
            ))
        else:
            logger.warning("Unknown toolset name %r — skipping. Check agent config for typos.", name)
    return toolsets


# --- Auto-injected capability constants ---

# Tool returns at or above this size (chars) are spilled to the overflow store instead of
# persisting in message history. ~500 lines of code: whole-file reads of typical source
# files pass through; larger sweeps, verbose search output, and context bombs spill.
# Chosen from read-distribution data + a feel-test (Oct 5); tune with live experience.
TOOL_OUTPUT_SPILL_THRESHOLD_CHARS: int = 20_000

# Spilled payloads are pruned (best-effort, background) after this age. Containers get no
# system-level temp cleanup, so this bounds disk growth between server container rebuilds.
TOOL_OUTPUT_SPILL_CLEANUP_AFTER: timedelta = timedelta(days=14)


def _build_capabilities() -> list[AgentCapability[AgentDeps]]:
    """Auto-injected capabilities applied to every constructed agent.

    - CompactionWarner: warns when the context window approaches the compaction threshold.
    - ToolReturnTimestamper: stamps string tool returns with the wall-clock timestamp header.
    - ToolOutputLimits: spills oversized tool returns to a store, replacing them in history
      with a handle + preview the model can page back through via the read_tool_result tool.
      Spill is lossless; Truncate is the fallback when the store cannot accept the write.
    """
    # Capability hook firing order (pydantic-ai, verified in source): before-hooks fire in
    # LIST order (first capability first), but after-hooks fire in REVERSED list order —
    # the LAST capability in this list sees the result first. Capabilities that must
    # transform a result before others see it go LAST; capabilities that must react to
    # the final transformed result go EARLY.
    return [
        CompactionWarner(),
        # ToolReturnTimestamper must run AFTER ToolOutputLimits' reduction (after_tool_execute
        # fires in REVERSED list order — later in list sees the result first), so the stamp
        # lands on the spill stand-in rather than the raw payload.
        ToolReturnTimestamper(),
        ToolOutputLimits(
            bands=[Band(over=TOOL_OUTPUT_SPILL_THRESHOLD_CHARS, action=Spill(then=Truncate()))],
            store=LocalFileOverflowStore(cleanup_after=TOOL_OUTPUT_SPILL_CLEANUP_AFTER),
            serializer=indented_json,
        ),
    ]


def get_or_create_agent_app_state(agent_app_state_reg: dict[str, AgentAppState], agent_id: str) -> AgentAppState:
    """Get or create an AgentAppState entry for the given agent_id."""
    # TODO: Memory leak on garbage agent_IDs or if there are a TON of registered agents being invoked
    if agent_id not in agent_app_state_reg:
        agent_app_state_reg[agent_id] = AgentAppState()
    return agent_app_state_reg[agent_id]


class AgentFactory:
    """Per-agent, per-request factory for building agents with locking.

    Constructed via FastAPI Depends with agent_id, rw/ro engines, and agent_app_state bound.
    Resolves (or creates) the agent's AppState entry at construction time, so the registry
    reference can be discarded after __init__. Routes call build_run_resources() for
    a fully configured AgentRunResources bundle.

    For deps-only access (no Agent), use build_deps from agent.deps directly.

    TODO: (low priority) Things have changed enough that we should reconsider this class,
    at this point its looking like it could just be a standalone CM which takes the args this class'
    constructor takes. At the same time, do a broader architecture review, including taking a look
    at a "StatefulAgent" class pattern: We could consider bundling AgentRunResources with run_stateful_agent
    and other similar methods. Could have StatefulAgent contain a sub-obj: one responsible for methods like load_messages.
    CRUD routes could then take just this sub-obj.
    Although the current approach does have nice isolation. We could also lean
    harder into FP instead of OOP. Basically just look at what the platform has become and consider if there
    is a different, thoughtful, cohesive design we should go for.
    """

    def __init__(self, agent_id: str, agent_app_state_reg: dict[str, AgentAppState], rw_engine: AsyncEngine, ro_engine: ReadOnlyEngine):
        """Resolve (or create) the agent slot from the registry, then discard the registry ref."""
        self._agent_id = agent_id
        self._agent_app_state = get_or_create_agent_app_state(agent_app_state_reg, agent_id)
        self._rw_engine = rw_engine
        self._ro_engine = ro_engine

    @asynccontextmanager
    async def build_run_resources(self) -> AsyncIterator[AgentRunResources]:
        """Async context manager that yields a configured AgentRunResources bundle.

        Wraps build_deps and constructs the Pydantic AI Agent with correct model and tools.
        Mints a CancellationToken after Agent construction succeeds and stores it on
        AgentAppState for the /cancel route; clears it in finally.

        Note: the returned Agent intentionally registers no Agent-level `instructions`;
        callers must pass `instructions=deps.agent_record.compiled_system_prompt` per run
        (handled by `run_stateful_agent`) so prompt caching sees static instructions while
        mid-turn compaction can swap in a freshly compiled prompt.
        """
        async with build_deps(self._agent_id, self._agent_app_state, self._rw_engine, self._ro_engine) as deps:
            agent_record = deps.agent_record
            agent_config = agent_record.agent_config
            model_settings = _build_model_settings(agent_config)
            toolsets = _construct_toolsets(agent_config.toolset_names)

            # Instructions are passed per-run by run_stateful_agent as a static string
            # (dynamic=False) so Anthropic/OpenRouter prompt caching places a breakpoint on
            # the system prompt while mid-turn compaction still picks up newly compiled prompts.
            agent = Agent(agent_config.model_name,
                          deps_type=AgentDeps,
                          name=agent_record.name,
                          tools=get_tools_for_agent(agent_config.tool_names),
                          toolsets=toolsets,
                          retries=agent_config.retries,
                          output_type=AgentOutput,
                          model_settings=model_settings,
                          capabilities=_build_capabilities())

            if isinstance(agent.model, OpenRouterModel):
                _apply_openrouter_workarounds(agent.model)

            # Mint token AFTER Agent construction succeeds — avoids exposing a token if
            # construction raises
            cancellation_token = CancellationToken()
            self._agent_app_state.cancellation_token = cancellation_token
            try:
                yield AgentRunResources(agent=agent, deps=deps, cancellation_token=cancellation_token)
            finally:
                self._agent_app_state.cancellation_token = None
