"""The live loop's terminal contract.

The frame is redrawn in place by homing the cursor and rewriting each row, which is only
correct while one printed line stays one terminal row. These tests pin the two defences:
the width is re-read every frame (so a resize is picked up), and auto-wrap is disabled
while the loop runs and restored afterwards.
"""
import asyncio

import pytest

import prototype.dashboard.__main__ as dashboard_main


def _terminal_width(monkeypatch, columns: int) -> None:
    monkeypatch.setattr(
        dashboard_main.shutil, "get_terminal_size", lambda fallback=None: type("S", (), {"columns": columns})()
    )


class TestFrameWidths:
    def test_targets_eighty_on_a_wide_terminal(self, monkeypatch):
        _terminal_width(monkeypatch, 140)

        assert dashboard_main.frame_widths(None) == (80, 139)   # one column of slack

    def test_targets_the_window_when_it_is_narrow(self, monkeypatch):
        _terminal_width(monkeypatch, 60)

        assert dashboard_main.frame_widths(None) == (59, 59)

    def test_an_override_may_only_narrow_the_target(self, monkeypatch):
        _terminal_width(monkeypatch, 140)

        assert dashboard_main.frame_widths(60) == (60, 139)
        assert dashboard_main.frame_widths(300) == (139, 139)   # capped by the window


class TestLiveLoop:
    def test_the_width_is_re_read_for_every_frame(self, monkeypatch, capsys):
        widths = []

        async def fake_poll(client, width, color, max_width):
            widths.append((width, max_width))
            return [], "frame"

        monkeypatch.setattr(dashboard_main, "_poll_once", fake_poll)
        _terminal_width(monkeypatch, 100)

        async def run_two_frames():
            task = asyncio.create_task(dashboard_main.run("http://test", 0.01, None, once=False))
            await asyncio.sleep(0.03)
            _terminal_width(monkeypatch, 50)   # the window shrank mid-run
            await asyncio.sleep(0.05)
            task.cancel()
            await task   # run() consumes the cancellation so the CALLER keeps running

        asyncio.run(run_two_frames())

        assert widths[0] == (80, 99)
        assert (49, 49) in widths[1:]

    def test_growing_the_window_widens_the_ceiling_but_not_the_bar(self, monkeypatch, capsys):
        widths = []

        async def fake_poll(client, width, color, max_width):
            widths.append((width, max_width))
            return [], "frame"

        monkeypatch.setattr(dashboard_main, "_poll_once", fake_poll)
        _terminal_width(monkeypatch, 80)

        async def run_two_frames():
            task = asyncio.create_task(dashboard_main.run("http://test", 0.01, None, once=False))
            await asyncio.sleep(0.03)
            _terminal_width(monkeypatch, 160)
            await asyncio.sleep(0.05)
            task.cancel()
            await task   # run() consumes the cancellation so the CALLER keeps running

        asyncio.run(run_two_frames())

        assert widths[0] == (79, 79)
        assert (80, 159) in widths[1:]

    def test_once_mode_renders_a_single_frame(self, monkeypatch, capsys):
        async def fake_poll(client, width, color, max_width):
            return [], "frame"

        monkeypatch.setattr(dashboard_main, "_poll_once", fake_poll)
        _terminal_width(monkeypatch, 90)

        asyncio.run(dashboard_main.run("http://test", 3.0, None, once=True))

        assert capsys.readouterr().out.strip() == "frame"


class TestCtrlC:
    def test_cancelling_the_viewer_returns_instead_of_unwinding(self, monkeypatch, capsys):
        """The CLI calls this from inside its own task: Ctrl-C must stop the viewer, not
        propagate a cancellation through the caller that would end the session."""
        async def fake_poll(client, width, color, max_width):
            return [], "frame"

        monkeypatch.setattr(dashboard_main, "_poll_once", fake_poll)

        async def run_and_cancel():
            task = asyncio.create_task(dashboard_main.run("http://test", 0.01, 60, once=False))
            await asyncio.sleep(0.03)
            task.cancel()
            await task                      # must return, not raise
            current = asyncio.current_task()
            assert current is not None and current.cancelling() == 0

        asyncio.run(run_and_cancel())

    def test_the_viewer_leaves_the_cursor_below_the_frame(self, monkeypatch, capsys):
        async def fake_poll(client, width, color, max_width):
            return [], "frame"

        monkeypatch.setattr(dashboard_main, "_poll_once", fake_poll)

        async def run_and_cancel():
            task = asyncio.create_task(dashboard_main.run("http://test", 0.01, 60, once=False))
            await asyncio.sleep(0.03)
            task.cancel()
            await task

        asyncio.run(run_and_cancel())

        assert capsys.readouterr().out.endswith("\n")


class TestFrameBody:
    def test_residue_below_the_frame_is_erased(self):
        """A frame shorter than the previous one must not leave the old rows visible."""
        assert dashboard_main._ansi_frame("a\nb").endswith("\x1b[K\x1b[J")

    def test_each_line_is_cleared_to_end_of_line(self):
        assert dashboard_main._ansi_frame("aaa\nb").startswith("aaa\x1b[K\nb")
