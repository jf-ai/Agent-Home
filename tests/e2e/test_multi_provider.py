"""E2E tests for multi-provider support.

Verifies that a single-turn agent run completes successfully across providers.
Requires API keys for each provider (via .env or exported env) — missing keys
fail loudly rather than skipping.

Run with: pytest tests/e2e -m e2e
"""
import httpx
import pytest

from tests.e2e.conftest import assert_run_completed, get_or_create_agent, send_message


@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param("anthropic:claude-haiku-4-5", id="anthropic"),
        pytest.param("together:zai-org/GLM-5.3-Flash", id="together-glm-5.3-flash"),
        pytest.param("openrouter:z-ai/glm-5.3-flash", id="openrouter-glm-5.3-flash"),
    ],
)
async def test_single_turn_responds(
    model_name: str,
    live_server: str,
    client: httpx.AsyncClient,
):
    """Agent completes a single-turn exchange for each provider."""
    agent_id = await get_or_create_agent(client, live_server, model_name)
    events = await send_message(client, live_server, agent_id, "Say 'hello' and nothing else.")

    assert_run_completed(events, model_name)
