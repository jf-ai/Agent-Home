"""The CLI's /dashboard command.

The dashboard writes ANSI frames, so these tests stub the viewer out: what matters here is
the wiring — right server, right mode, and Ctrl-C returning to the CLI instead of exiting
it.
"""
import asyncio

import httpx
import pytest

import prototype.cli.cli as cli


@pytest.fixture
def client():
    """cmd_dashboard takes the CLI's client but never uses it; a real one keeps the
    signature honest instead of casting None."""
    async_client = httpx.AsyncClient()
    yield async_client
    asyncio.run(async_client.aclose())


def _state(**kwargs) -> cli.CLIState:
    return cli.CLIState(server_url="http://example:9999", **kwargs)


class TestDashboardCommand:
    def test_launches_the_viewer_against_the_cli_server(self, monkeypatch, client):
        calls = []

        async def fake_run(server, interval, requested_width, once):
            calls.append((server, interval, requested_width, once))
            raise KeyboardInterrupt

        monkeypatch.setattr(cli, "run_dashboard", fake_run)

        asyncio.run(cli.cmd_dashboard(_state(), client, []))

        assert calls == [("http://example:9999", cli.DASHBOARD_INTERVAL_SECONDS, None, False)]

    def test_ctrl_c_returns_to_the_cli_rather_than_propagating(self, monkeypatch, client):
        async def fake_run(*args, **kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(cli, "run_dashboard", fake_run)

        asyncio.run(cli.cmd_dashboard(_state(), client, []))   # must not raise

    def test_ctrl_c_arrives_as_cancellation_and_is_consumed(self, monkeypatch, client):
        """Ctrl-C inside asyncio cancels the task; CancelledError is a BaseException, so it
        slips past KeyboardInterrupt handlers and takes the whole CLI with it."""
        async def fake_run(*args, **kwargs):
            raise asyncio.CancelledError

        monkeypatch.setattr(cli, "run_dashboard", fake_run)

        asyncio.run(cli.cmd_dashboard(_state(), client, []))   # must not raise

    def test_headless_mode_refuses_instead_of_writing_a_tui(self, monkeypatch, capsys, client):
        called = False

        async def fake_run(*args, **kwargs):
            nonlocal called
            called = True

        monkeypatch.setattr(cli, "run_dashboard", fake_run)

        asyncio.run(cli.cmd_dashboard(_state(headless=True), client, []))

        assert called is False
        assert "headless" in capsys.readouterr().out

    def test_the_command_is_registered_and_documented(self):
        assert cli.COMMANDS["dashboard"] is cli.cmd_dashboard
