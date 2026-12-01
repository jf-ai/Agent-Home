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
# Bar target: the frame is laid out for this width on wide terminals, leaving the rest of
# the window as room for a bar to overrun into. Most frames sit here.
TARGET_WIDTH = 80
_IDLE_BACKOFF = 3


def _ansi_frame(frame: str) -> str:
    """Frame body, each line cleared to EOL, then everything below the frame erased.

    Clear-to-EOL handles a line that shrank; erase-below handles the frame itself
    shrinking. Without the latter, a frame with fewer rows than its predecessor leaves the
    old rows underneath it — which is what a wrapped footer used to do: the frame grew by
    a row, the next frame didn't cover it, and the tail of the old footer stayed on screen.
    """
    return "\x1b[K\n".join(frame.splitlines()) + "\x1b[K\x1b[J"


async def _poll_once(client: httpx.AsyncClient, width: int, color: bool, max_width: int):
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
    return statuses, render_dashboard(statuses, width=width, color=color, max_width=max_width)


async def run(server: str, interval: float, requested_width: int | None, once: bool) -> None:
    color = sys.stdout.isatty()
    async with httpx.AsyncClient(base_url=server, timeout=10) as client:
        if once:
            width, limit = frame_widths(requested_width)
            statuses, frame = await _poll_once(client, width, color, limit)
            print(frame if statuses is not None else f"error: {frame}")
            return

        print(_CLEAR, end="")
        try:
            await _poll_forever(client, interval, requested_width, color)
        except (KeyboardInterrupt, asyncio.CancelledError):
            # Ctrl-C is how you leave a full-screen view. Under asyncio it arrives as
            # CancelledError at the innermost await (inside THIS task — the same one the
            # caller is running, so consuming it here returns control to the caller rather
            # than unwinding through it). uncancel() clears the flag so a later Ctrl-C
            # starts from a clean count.
            task = asyncio.current_task()
            if task is not None:
                task.uncancel()
        finally:
            print()  # drop below the last frame so the next prompt is not inside it


async def _poll_forever(
    client: httpx.AsyncClient, interval: float, requested_width: int | None, color: bool
) -> None:
    backoff = 1
    while True:
        # Re-read every frame: get_terminal_size is one ioctl, so a resize mid-run is
        # picked up rather than leaving the frame laid out for the old width.
        width, limit = frame_widths(requested_width)
        statuses, frame = await _poll_once(client, width, color, limit)
        if statuses is None:
            print(_HOME + _ansi_frame(frame), end="", flush=True)  # error banner
        else:
            if any(status.active for status in statuses):
                backoff = 1  # something is running — poll fast
            print(_HOME + _ansi_frame(frame), end="", flush=True)
        await asyncio.sleep(interval * backoff)
        backoff = min(backoff * _IDLE_BACKOFF, _IDLE_BACKOFF)


def frame_widths(requested: int | None) -> tuple[int, int]:
    """(bar target, hard ceiling) for the current terminal.

    The bar targets TARGET_WIDTH, or the window if it is narrower, or --width if asked for
    something smaller. The ceiling is the window itself: spare columns to the right are
    legal room for an over-budget bar to overrun into, but the terminal will wrap anything
    past its edge, so that is where every line stops.
    """
    # One column of slack: writing exactly the terminal's width leaves the cursor in a
    # pending-wrap state, and the following newline then wraps an extra row. Every full
    # frame would creep down by one, which is the "it still wraps" bug.
    terminal = max(1, shutil.get_terminal_size(fallback=(TARGET_WIDTH, 24)).columns - 1)
    target = min(requested if requested is not None else TARGET_WIDTH, terminal)
    return target, terminal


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
        asyncio.run(run(args.server, args.interval, args.width, args.once))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
