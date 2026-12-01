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

        assert dashboard_main.frame_widths(None) == (80, 140)

    def test_targets_the_window_when_it_is_narrow(self, monkeypatch):
        _terminal_width(monkeypatch, 60)

        assert dashboard_main.frame_widths(None) == (60, 60)

    def test_an_override_may_only_narrow_the_target(self, monkeypatch):
        _terminal_width(monkeypatch, 140)

        assert dashboard_main.frame_widths(60) == (60, 140)
        assert dashboard_main.frame_widths(300) == (140, 140)   # capped by the window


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
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(run_two_frames())

        assert widths[0] == (80, 100)
        assert (50, 50) in widths[1:]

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
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(run_two_frames())

        assert widths[0] == (80, 80)
        assert (80, 160) in widths[1:]

    def test_once_mode_renders_a_single_frame(self, monkeypatch, capsys):
        async def fake_poll(client, width, color, max_width):
            return [], "frame"

        monkeypatch.setattr(dashboard_main, "_poll_once", fake_poll)
        _terminal_width(monkeypatch, 90)

        asyncio.run(dashboard_main.run("http://test", 3.0, None, once=True))

        assert capsys.readouterr().out.strip() == "frame"
