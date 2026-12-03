"""Context dashboard entry point.

Usage:
    python -m prototype.dashboard --once                # one frame, exit
    python -m prototype.dashboard --interval 3          # live loop (Ctrl-C exits)
    python -m prototype.dashboard --server http://host:8008

The live loop polls the server and re-renders in place. Poll rate adapts to activity:
fast while any agent is running (the server reports `active` from the agent lock), backed
off (×3) while everything is idle. Zero TUI dependencies — plain ANSI cursor repositioning.

Everything except argument parsing lives in runner.py: this module is the entry point, and
importing an entry point from elsewhere is how a script becomes impossible to import.
"""
import argparse
import asyncio

from prototype.dashboard.runner import run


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
