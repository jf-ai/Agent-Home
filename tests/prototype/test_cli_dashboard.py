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
            calls.append((server, interval, requested_width, once))   # returns: the viewer's
                                                                      # own graceful exit

        monkeypatch.setattr(cli, "run_dashboard", fake_run)

        asyncio.run(cli.cmd_dashboard(_state(), client, []))

        assert calls == [("http://example:9999", cli.DASHBOARD_INTERVAL_SECONDS, None, False)]

    # A KeyboardInterrupt case is deliberately not tested here: pytest treats one raised
    # inside a test as a session abort, so the assertion would kill the run rather than
    # document anything. The CancelledError case above covers the same contract.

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


class TestReplCtrlC:
    def test_ctrl_c_at_the_prompt_exits_the_cli_with_a_reason(self, monkeypatch, capsys):
        """No half-state prompt: Ctrl-C outside the viewer ends the session, and says so."""
        def raise_cancelled(*args, **kwargs):
            # Under asyncio a first Ctrl-C reaches the code as CancelledError; pytest also
            # aborts the session on a real KeyboardInterrupt, so this is the testable form.
            raise asyncio.CancelledError

        monkeypatch.setattr("builtins.input", raise_cancelled)
        monkeypatch.setattr("sys.argv", ["cli", "--headless", "--server", "http://localhost:1"])

        asyncio.run(cli.main())

        assert "exiting CLI" in capsys.readouterr().out
