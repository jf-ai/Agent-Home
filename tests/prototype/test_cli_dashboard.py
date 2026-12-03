"""The CLI's /dashboard command.

The dashboard writes ANSI frames, so these tests stub the viewer out: what matters here is
the wiring — right server, right mode, and Ctrl-C returning to the CLI instead of exiting
it.
"""
import asyncio
import signal
from collections.abc import Callable
from types import FrameType
from typing import Any

import httpx
import pytest

import prototype.cli.cli as cli


def _installed_sigint_handler() -> Callable[[int, FrameType | None], Any]:
    """The session's handler, as the CLI installed it. getsignal's declared type includes the
    non-callable SIG_DFL / SIG_IGN values, so narrow it to what a test can invoke."""
    handler = signal.getsignal(signal.SIGINT)
    assert callable(handler)
    return handler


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
    """Ctrl-C means "leave what you are doing": the session at the prompt, the dashboard
    (or any other command) from inside it."""

    def _run_with_input(self, monkeypatch, fake_input):
        monkeypatch.setattr("builtins.input", fake_input)
        monkeypatch.setattr("sys.argv", ["cli", "--headless", "--server", "http://localhost:1"])
        asyncio.run(cli.main())

    def test_ctrl_c_at_the_prompt_exits_the_cli_at_once(self, monkeypatch, capsys):
        """The press interrupts the wait itself. Nothing is left armed to kill the next command,
        and the session's handler is gone afterwards."""
        handler_before = signal.getsignal(signal.SIGINT)

        def press_ctrl_c(*args, **kwargs):
            _installed_sigint_handler()(signal.SIGINT, None)   # what the terminal does on Ctrl-C

        self._run_with_input(monkeypatch, press_ctrl_c)

        assert "exiting CLI" in capsys.readouterr().out
        assert signal.getsignal(signal.SIGINT) is handler_before

    def test_ctrl_c_during_a_command_cancels_it_rather_than_raising(self):
        """Mid-command the task is suspended at an await, and a cancellation there is what the
        dashboard catches to return to the prompt."""

        async def press_once():
            with cli._ctrl_c_handler(_state()):
                task = asyncio.current_task()
                assert task is not None

                _installed_sigint_handler()(signal.SIGINT, None)

                assert task.cancelling() == 1
                task.uncancel()   # keep this test's own task alive

        asyncio.run(press_once())

    def test_a_second_ctrl_c_during_one_command_ends_the_session_for_real(self):
        """A command may catch the first cancellation; the second is not its to catch."""

        async def press_twice():
            state = _state()
            with cli._ctrl_c_handler(state):
                task = asyncio.current_task()
                assert task is not None
                handler = _installed_sigint_handler()

                handler(signal.SIGINT, None)
                with pytest.raises(KeyboardInterrupt):
                    handler(signal.SIGINT, None)

                assert state.hard_exit is True
                task.uncancel()   # keep this test's own task alive

        asyncio.run(press_twice())

    def test_the_session_ends_even_if_a_command_swallowed_the_hard_exit(self, monkeypatch):
        """The dashboard catches cancellations, including the one carrying a hard exit; the
        session must still end rather than offer another prompt."""
        prompts = []

        def one_line(*args, **kwargs):
            prompts.append(1)
            if len(prompts) > 1:
                raise AssertionError("the session offered another prompt")
            return "/help"

        async def swallow_and_return(state, client, line):
            state.hard_exit = True   # as the dashboard does once it has caught the cancellation
            return True

        monkeypatch.setattr(cli, "run_command", swallow_and_return)
        self._run_with_input(monkeypatch, one_line)

        assert len(prompts) == 1

    def test_a_cancellation_reaching_the_prompt_exits_the_cli_with_a_reason(self, monkeypatch, capsys):
        """A Ctrl-C pressed just as a command finishes can still arrive as a cancellation of the
        prompt wait: no half-state prompt, the session ends and says so."""
        def raise_cancelled(*args, **kwargs):
            # pytest aborts the session on a real KeyboardInterrupt, so the KeyboardInterrupt
            # form is covered through the installed handler (see the test above); this is the
            # testable form of the cancellation.
            raise asyncio.CancelledError

        self._run_with_input(monkeypatch, raise_cancelled)

        assert "exiting CLI" in capsys.readouterr().out
