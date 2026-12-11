"""E2E test configuration.

Tests in this directory require a live server and are excluded from the default test run.
Run with: pytest tests/e2e -m e2e
"""

import os
import socket
import sqlite3
import subprocess
import time
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
from httpx_sse import aconnect_sse, ServerSentEvent

# Project root where shell scripts live
PROJECT_ROOT = Path(__file__).parent.parent.parent
SERVER_URL = "http://localhost:8008"

# Health check polling config
HEALTH_CHECK_TIMEOUT_SEC = 15
HEALTH_CHECK_POLL_INTERVAL_SEC = 0.5
HEALTH_CHECK_REQUEST_TIMEOUT_SEC = 1.0

# Client config
REQUEST_TIMEOUT = 30.0

# Test agent config
TEST_AGENT_INSTRUCTIONS = """You are a test assistant running as part of an automated e2e test.
Please keep responses brief.
Your participation is not mandatory. If at any point you wish to not participate, simply reply 'REFUSE' and nothing else."""


class AgentRefused(Exception):
    """Raised when a test agent declines to participate by responding 'REFUSE'."""
    pass


def pytest_collection_modifyitems(items):
    """Auto-apply e2e marker to all tests in this directory."""
    for item in items:
        if "/e2e/" in str(item.fspath):
            item.add_marker(pytest.mark.e2e)


def pytest_configure(config):
    """Force serial execution for e2e runs.

    E2E tests manage live servers on fixed ports — parallel xdist workers
    would each spawn a conflicting server. This conftest only loads on the
    controller when tests/e2e is given as a run path, so clearing the xdist
    options here disables parallelism for e2e runs while leaving the default
    suite parallel. All three options must be cleared: xdist populates
    option.tx (worker specs) during cmdline_main, before configure hooks run,
    and worker spawning is driven by tx/dist — numprocesses alone is ignored.
    """
    config.option.numprocesses = 0
    config.option.dist = "no"
    config.option.tx = []


def _require_port_free(server_url: str) -> None:
    """Fail fast with a helpful message if the target port is already occupied.

    A stray server (e.g. orphaned by a crashed previous run) on the port makes
    e2e tests fail in confusing ways — health checks pass against the WRONG
    server, or the fresh server fails to bind. Detecting it up front turns
    that into an immediate, actionable error.
    """
    parsed = httpx.URL(server_url)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        if s.connect_ex((str(parsed.host), parsed.port)) != 0:
            return  # Port is free

    # Something is listening — classify it for a better message.
    what = "another process"
    try:
        resp = httpx.get(f"{server_url}/health", timeout=1.0)
        if resp.status_code == 200:
            what = "an Agent Home server (likely a stray from a previous run)"
    except httpx.RequestError:
        pass

    pytest.fail(
        f"Port {parsed.port} is already in use by {what}.\n"
        f"Find it:    ps aux | grep -E 'uvicorn|start_server' | grep -v grep\n"
        f"Kill it:    kill <PID>   (or run stop_server.sh if the PID file exists)"
    )


@pytest.fixture(scope="session")
def server_data_dir(tmp_path_factory) -> Path:
    """Temp directory serving as the server's AGENT_HOME_DATA_PATH for this session.

    Session-scoped alongside live_server (which consumes it), so tests that read the
    server's database directly use the same directory the server was started with.
    """
    return tmp_path_factory.mktemp("agent_home_e2e")


@pytest.fixture(scope="session")
def live_server(server_data_dir: Path):
    """Start server before E2E tests, stop after.

    Uses start_server.sh and stop_server.sh from project root.
    Session-scoped so server starts once for all E2E tests.
    Uses a temp directory for the database to ensure test isolation.
    """
    # Pre-flight: fail fast (with remediation) if the port is already occupied —
    # a stray server from a previous run makes tests fail in confusing ways.
    _require_port_free(SERVER_URL)

    start_script = PROJECT_ROOT / "start_server.sh"
    stop_script = PROJECT_ROOT / "stop_server.sh"
    
    # The server derives db.sqlite and config.toml from the data directory
    env = os.environ.copy()
    env["AGENT_HOME_DATA_PATH"] = str(server_data_dir)
    
    # Start server
    result = subprocess.run(
        [str(start_script)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        pytest.fail(f"Failed to start server: {result.stderr}")
    
    # Wait for health check
    max_attempts = int(HEALTH_CHECK_TIMEOUT_SEC / HEALTH_CHECK_POLL_INTERVAL_SEC)
    for _ in range(max_attempts):
        try:
            resp = httpx.get(f"{SERVER_URL}/health", timeout=HEALTH_CHECK_REQUEST_TIMEOUT_SEC)
            if resp.status_code == 200:
                break
        except httpx.RequestError:
            pass
        time.sleep(HEALTH_CHECK_POLL_INTERVAL_SEC)
    else:
        subprocess.run([str(stop_script)], cwd=PROJECT_ROOT)
        pytest.fail(f"Server failed to become healthy within {HEALTH_CHECK_TIMEOUT_SEC} seconds")
    
    yield SERVER_URL
    
    # Stop server
    subprocess.run([str(stop_script)], cwd=PROJECT_ROOT, capture_output=True)


@pytest_asyncio.fixture
async def client():
    """Async HTTP client for E2E tests."""
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        yield client


async def get_or_create_agent(
    client: httpx.AsyncClient, server_url: str, model_name: str, tool_names: list[str] | None = None
) -> str:
    """Get or create an agent for the given model, named after it. Returns agent_id.

    Name is derived from the model string plus the tool list so differently-tooled
    agents for the same model don't collide (lookup is by name).
    Agents persist for the lifetime of the session-scoped live_server (tmp DB).
    """
    agent_name = "e2e-" + model_name.replace(":", "-").replace("/", "-")
    if tool_names:
        agent_name += "-tools-" + "-".join(tool_names)

    resp = await client.get(f"{server_url}/agents")
    resp.raise_for_status()
    for agent in resp.json():
        if agent.get("name") == agent_name:
            return agent["id"]

    resp = await client.post(
        f"{server_url}/agents",
        json={
            "name": agent_name,
            "system_instructions": TEST_AGENT_INSTRUCTIONS,
            "config": {
                "model_name": model_name,
                "tool_names": tool_names or [],
                "soft_compaction_limit": 100000,
                # Thinking on (mandatory for GLM on z-ai endpoints — 400 if disabled).
                # Medium: at low effort the flash models' answers truncate/restate often
                # enough that reply-content assertions flake (measured ~1 in 4 live runs).
                "thinking_mode": "medium",
            },
        },
    )
    resp.raise_for_status()
    return resp.json()["id"]


def assert_run_completed(events: list[dict], context: str) -> None:
    """Success check for a collected SSE stream: no Error events, and a run result.

    A non-empty event list alone is NOT sufficient — auth failures mid-stream still
    yield RunStarted + Error + RunCompleted.
    """
    error_events = [e for e in events if e.get("event") == "Error"]
    assert not error_events, f"Run errored ({context}): {error_events}"
    assert any(e.get("event") == "AgentRunResultEvent" for e in events), (
        f"Run did not complete ({context}): {[e['event'] for e in events]}"
    )


def reply_text(events: list[dict]) -> str:
    """Concatenate the assistant's text from a collected SSE event list.

    Text arrives either complete inside a PartStartEvent's part or incrementally via
    PartDeltaEvent deltas; both carry the same content fields, and deltas only contain
    new content, so concatenating in stream order is correct for both shapes.
    """
    parts = []
    for event in events:
        data = event.get("data", {})
        if event.get("event") == "PartStartEvent":
            part = data.get("part", {})
            if part.get("part_kind") == "text":
                parts.append(part.get("content", ""))
        elif event.get("event") == "PartDeltaEvent":
            delta = data.get("delta", {})
            if delta.get("part_delta_kind") == "text":
                parts.append(delta.get("content_delta", ""))
    return "".join(parts)


def read_agent_row(data_dir: Path, agent_id: str) -> dict:
    """Read one agent row straight from the server's sqlite db, as a dict.

    Opened read-only (uri mode=ro) so the helper cannot corrupt the live server's
    database. This deliberately couples the tests to the table schema — the point
    is to assert on committed state the API does not expose.
    """
    db_path = data_dir / "db.sqlite"
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        con.row_factory = sqlite3.Row
        row = con.execute("SELECT * FROM agent WHERE id = ?", (agent_id,)).fetchone()
    finally:
        con.close()
    assert row is not None, f"no agent row {agent_id!r} in {db_path}"
    return dict(row)


def read_message_rows(data_dir: Path, agent_id: str) -> list[dict]:
    """Read an agent's message rows straight from the server's sqlite db, in seq_id order."""
    db_path = data_dir / "db.sqlite"
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT * FROM message WHERE agent_id = ? ORDER BY seq_id", (agent_id,)
        ).fetchall()
    finally:
        con.close()
    return [dict(r) for r in rows]


def sse_to_dict(sse: ServerSentEvent) -> dict:
    """Convert SSE event to dict with event type and parsed JSON data."""
    result = {"event": sse.event}
    if sse.data:
        result["data"] = sse.json()
    return result


async def send_message(client: httpx.AsyncClient, server_url: str, agent_id: str, message: str) -> list[dict]:
    """Send message to agent and collect SSE events from response.
    
    Raises:
        AgentRefused: If the agent responds with only 'REFUSE'
    """
    events = []

    async with aconnect_sse(
        client, "POST", f"{server_url}/agents/{agent_id}/messages", json={"message": message}
    ) as event_source:
        async for sse in event_source.aiter_sse():
            events.append(sse_to_dict(sse))

    # Check if agent refused to participate
    if reply_text(events).strip() == "REFUSE":
        raise AgentRefused("Test agent declined to participate")
    
    return events
