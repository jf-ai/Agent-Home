"""Context dashboard entry point.

Usage:
    python -m prototype.dashboard --once                # one frame, exit
    python -m prototype.dashboard --interval 3          # live loop (Ctrl-C exits)
    python -m prototype.dashboard --server http://host:8008

The live loop polls the server and re-renders in place. Poll rate adapts to activity:
fast while any agent is running (the server reports `active` from the agent lock), backed
off (×3) while everything is idle. Zero TUI dependencies — plain ANSI cursor repositioning.
"""
import argparse
import asyncio
import shutil
import sys

import httpx

from prototype.dashboard.fetcher import fetch_dashboard_statuses
from prototype.dashboard.render import render_dashboard

# ANSI: clear screen + home, then home-only for subsequent frames (no flicker)
_CLEAR = "\x1b[2J\x1b[H"
_HOME = "\x1b[H"
# DECAWM: with auto-wrap off, a line that outruns the window is clipped at the right margin
# instead of wrapping onto the next row. The redraw assumes one printed line = one row, so
# a stray wrap would shift every subsequent row and leave residue behind it. Restored in
# `finally`, since leaving a user's terminal with wrapping disabled would be rude.
_NO_WRAP = "\x1b[?7l"
_WRAP = "\x1b[?7h"
_IDLE_BACKOFF = 3


def _ansi_frame(frame: str) -> str:
    """Join lines with clear-to-EOL so a shrinking frame doesn't leave residue (e.g. a
    dropped ' (active)' tag lingering on screen)."""
    return "\x1b[K\n".join(frame.splitlines()) + "\x1b[K"


async def _poll_once(client: httpx.AsyncClient, width: int, color: bool):
    """Fetch and render one frame. Returns (None, message) on failure; the caller prints it.

    Failures are printed, never swallowed: a 500 carries an actionable detail from the
    server (e.g. which agent has an inconsistent DB row), and a payload that doesn't match
    the contract means client and server disagree — both must be visible on screen.
    """
    try:
        statuses = await fetch_dashboard_statuses(client)
    except httpx.HTTPStatusError as e:
        return None, f"server error {e.response.status_code}: {e.response.text}"
    except httpx.HTTPError as e:
        return None, f"server unreachable: {e.__class__.__name__}: {e}"
    except Exception as e:  # Unexpected payload shape: surface it, don't die on a monitor.
        return None, f"unexpected status response: {e.__class__.__name__}: {e}"
    return statuses, render_dashboard(statuses, width=width, color=color)


async def run(server: str, interval: float, requested_width: int | None, once: bool) -> None:
    color = sys.stdout.isatty()
    async with httpx.AsyncClient(base_url=server, timeout=10) as client:
        if once:
            statuses, frame = await _poll_once(client, frame_width(requested_width), color)
            print(frame if statuses is not None else f"error: {frame}")
            return

        print(_CLEAR + _NO_WRAP, end="")
        try:
            await _poll_forever(client, interval, requested_width, color)
        finally:
            print(_WRAP, end="", flush=True)


async def _poll_forever(
    client: httpx.AsyncClient, interval: float, requested_width: int | None, color: bool
) -> None:
    backoff = 1
    while True:
        # Re-read every frame: get_terminal_size is one ioctl, so a resize mid-run is
        # picked up rather than leaving the frame laid out for the old width.
        width = frame_width(requested_width)
        statuses, frame = await _poll_once(client, width, color)
        if statuses is None:
            print(_HOME + _ansi_frame(frame), end="", flush=True)  # error banner
        else:
            if any(status.active for status in statuses):
                backoff = 1  # something is running — poll fast
            print(_HOME + _ansi_frame(frame), end="", flush=True)
        await asyncio.sleep(interval * backoff)
        backoff = min(backoff * _IDLE_BACKOFF, _IDLE_BACKOFF)


def frame_width(requested: int | None) -> int:
    """Frame width: the terminal's, unless --width asks for something narrower.

    Narrower is safe (nothing wraps); wider is not, because the terminal would wrap the
    line and the redraw assumes one line is one row. So the terminal is the ceiling.
    """
    terminal = shutil.get_terminal_size(fallback=(80, 24)).columns
    return min(requested, terminal) if requested else terminal


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Agent Home context dashboard")
    parser.add_argument("--server", default="http://localhost:8008")
    parser.add_argument("--interval", type=float, default=3.0, help="base poll seconds")
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="frame width in columns (default and maximum: the terminal's width)",
    )
    parser.add_argument("--once", action="store_true", help="render one frame and exit")
    args = parser.parse_args()

    try:
        asyncio.run(run(args.server, args.interval, frame_width(args.width), args.once))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
