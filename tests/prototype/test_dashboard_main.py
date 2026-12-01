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


class TestFrameWidth:
    def test_defaults_to_the_terminal_width(self, monkeypatch):
        _terminal_width(monkeypatch, 137)

        assert dashboard_main.frame_width(None) == 137

    def test_an_override_may_only_narrow(self, monkeypatch):
        _terminal_width(monkeypatch, 80)

        assert dashboard_main.frame_width(60) == 60
        assert dashboard_main.frame_width(120) == 80   # the terminal is the ceiling


class TestLiveLoop:
    def test_auto_wrap_is_disabled_while_running_and_restored_after(self, monkeypatch, capsys):
        async def fake_poll(client, width, color):
            return [], "frame"

        monkeypatch.setattr(dashboard_main, "_poll_once", fake_poll)

        async def run_until_cancelled():
            task = asyncio.create_task(dashboard_main.run("http://test", 0.01, 60, once=False))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(run_until_cancelled())

        output = capsys.readouterr().out
        assert output.count(dashboard_main._NO_WRAP) == 1
        assert output.rstrip().endswith(dashboard_main._WRAP)

    def test_the_width_is_re_read_for_every_frame(self, monkeypatch, capsys):
        widths = []

        async def fake_poll(client, width, color):
            widths.append(width)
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

        assert widths[0] == 100
        assert 50 in widths[1:]

    def test_once_mode_neither_disables_wrapping_nor_loops(self, monkeypatch, capsys):
        async def fake_poll(client, width, color):
            return [], "frame"

        monkeypatch.setattr(dashboard_main, "_poll_once", fake_poll)
        _terminal_width(monkeypatch, 90)

        asyncio.run(dashboard_main.run("http://test", 3.0, None, once=True))

        output = capsys.readouterr().out
        assert dashboard_main._NO_WRAP not in output
        assert "frame" in output
