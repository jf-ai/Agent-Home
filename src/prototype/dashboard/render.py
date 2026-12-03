"""Pure renderer for the context dashboard.

Takes a list of AgentContextStatus (the computed numbers) and produces a terminal frame
as a string. Knows nothing about HTTP, the DB, or estimation — if you are reading a
response payload or dividing byte counts here, that logic belongs in the fetcher.

Frame shape (no-color mode; color mode fills the same geometry with colored blocks
instead of the ASCII symbols):

    Opus (active)
    [////////------------#################            |     ]
     tools=2.1k  sys=4.5k  msgs=31.2k  total=37.8k  | soft=60k
"""
import re
import unicodedata
from collections.abc import Sequence

from prototype.dashboard.types import AgentContextStatus

# Segments render in this order left-to-right, sourcing the AgentContextStatus
# attribute named in _SEGMENT_ATTRS.
SEGMENT_ORDER = ("tools", "sys", "msgs")
_SEGMENT_ATTRS = {"tools": "tool_tokens", "sys": "sys_tokens", "msgs": "msg_tokens"}

# Palette entries: (fill char, ANSI color code). No-color mode uses the fill chars only;
# color mode uses '█' blocks tinted with the ANSI codes. 256-color codes used for hues
# basic ANSI lacks (purple, orange).
PALETTE = {
    "tools": ("/", "\x1b[96m"),        # bright cyan
    "sys": ("-", "\x1b[38;5;128m"),    # purple (deep magenta)
    "msgs": ("#", "\x1b[94m"),         # bright blue
    "marker": ("|", "\x1b[38;5;208m"), # orange
    "empty": (" ", ""),
}
RESET = "\x1b[0m"
DIM = "\x1b[2m"
GREEN = "\x1b[92m"
YELLOW = "\x1b[93m"

FOOTER = "tools/sys are bytes/4 estimates of provider-visible content; msgs = total − (tools+sys); total is provider-reported"
FOOTER_STALE = "(stale) = measured before the most recent compaction; clears at the next response"


ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _char_width(char: str) -> int:
    """Display columns a character occupies: East Asian wide and fullwidth characters take
    two, combining marks and format characters (ZWJ, variation selectors) take none, the
    rest take one.

    Emoji that terminals draw double-wide but Unicode classifies as narrow still count as
    one — covering those needs the emoji-presentation tables (the wcwidth package). CJK,
    the unambiguous case, is covered.
    """
    if unicodedata.category(char) in ("Mn", "Me", "Cf"):
        return 0
    return 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1


def _columns(text: str) -> int:
    """Display columns `text` occupies, by the measure _char_width defines."""
    return sum(_char_width(char) for char in text)


def vanish_beyond(line: str, width: int) -> str:
    """Drop anything past `width` display columns, keeping escape sequences intact.

    Columns are display columns, not code points: a wide character that would straddle the
    limit is dropped whole rather than split across the wrap.

    The renderer relies on "one printed line = one terminal row". A longer line soft-wraps
    and slides the whole frame out of alignment on the next redraw, so every line is
    clamped here rather than trusting the caller's width to match the window. Escape
    sequences take no columns and must survive truncation; a colour left open at the cut is
    closed with a reset so the next line doesn't inherit it.
    """
    out: list[str] = []
    columns = 0
    color_open = False
    position = 0
    while position < len(line):
        escape = ANSI_ESCAPE.match(line, position)
        if escape:
            sequence = escape.group()
            out.append(sequence)
            if sequence.endswith("m"):
                color_open = sequence not in ("\x1b[m", "\x1b[0m")
            position = escape.end()
            continue
        char_width = _char_width(line[position])
        if columns + char_width > width:
            if color_open:
                out.append(RESET)
            break
        out.append(line[position])
        columns += char_width
        position += 1
    return "".join(out)


def wrap_to_width(text: str, width: int) -> list[str]:
    """Break prose into lines of at most `width` columns at word boundaries.

    Used for the footers: they are sentences, so truncating them loses meaning, but letting
    the terminal wrap them would desynchronise the in-place redraw. Wrapping here keeps the
    text whole and the frame's row accounting honest.
    """
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}" if current else word
        if _columns(candidate) <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _fmt_tokens(n: int | None) -> str:
    if n is None:
        return "?"
    if n < 1000:
        return str(n)
    return f"{n / 1000:.1f}k"


def _segment_widths(status: AgentContextStatus, inner: int, scale: float) -> dict[str, int]:
    """Proportional segment widths; 'msgs' absorbs rounding remainder."""
    if status.total_tokens is None or status.total_tokens == 0:
        return {seg: 0 for seg in SEGMENT_ORDER}
    widths = {}
    used = 0
    for seg in SEGMENT_ORDER[:-1]:
        value = getattr(status, _SEGMENT_ATTRS[seg]) or 0
        w = int(value / scale * inner)
        widths[seg] = w
        used += w
    widths["msgs"] = max(0, int(status.total_tokens / scale * inner) - used)
    return widths


def _render_bar(status: AgentContextStatus, inner: int, color: bool) -> str:
    """The bar is scaled to the agent's own budget, not to its current usage.

    Pinning the scale to soft_limit (with headroom so the marker sits inside the bar)
    keeps every agent's bar meaning the same thing: how much of ITS budget is spent. A
    scale that grows with usage would make an agent three times over its limit draw the
    same picture as one ten times over, because each would rescale to its own total.

    Past the budget the fill simply continues through and beyond the closing bracket. The
    ']' marks where the budget ends, not where the drawing stops, so a saturated bar is
    distinguishable from an endless one by the colour continuing past the bracket.
    """
    scale = (status.soft_limit or status.total_tokens or 1) * 1.1

    if status.total_tokens is None:
        body = "no usage data yet"
        return f"[{body.center(inner)[:inner]}]"

    widths = _segment_widths(status, inner, scale)
    filled: list[str] = []
    for seg in SEGMENT_ORDER:
        fill, ansi = PALETTE[seg]
        filled.extend([f"{ansi}█{RESET}" if color else fill] * widths[seg])

    # The soft-limit marker is a position, not a decoration: it is drawn at its column
    # whether or not the fill has reached it, exactly like ']' marks the end of the budget.
    # Replacing a filled cell is the point — it says "you are past here".
    marker_col = int(status.soft_limit / scale * inner) if status.soft_limit is not None else None
    if marker_col is not None and marker_col < inner:
        if marker_col >= len(filled):
            filled.extend([PALETTE["empty"][0]] * (inner - len(filled)))
        filled[marker_col] = f"{PALETTE['marker'][1]}│{RESET}" if color else PALETTE["marker"][0]

    if len(filled) <= inner:
        filled.extend([PALETTE["empty"][0]] * (inner - len(filled)))
        return f"[{''.join(filled)}]"
    return f"[{''.join(filled[:inner])}]{''.join(filled[inner:])}"


def _render_annotations(status: AgentContextStatus, color: bool) -> str:
    # Each segment's label is tinted with the segment's bar color, linking the numbers
    # to the regions by hue (order matches the bar left-to-right).
    parts = []
    for seg in SEGMENT_ORDER:
        label = f"{seg}={_fmt_tokens(getattr(status, _SEGMENT_ATTRS[seg]))}"
        ansi = PALETTE[seg][1]
        parts.append(f"{ansi}{label}{RESET}" if color and ansi else label)
    parts.append(f"total={_fmt_tokens(status.total_tokens)}")
    line = "  ".join(parts)
    if status.soft_limit is not None:
        marker = f"| soft={_fmt_tokens(status.soft_limit)}"
        if color:
            line += f"  {PALETTE['marker'][1]}{marker}{RESET}"
        else:
            line += f"  {marker}"
    return line


def _render_name_line(status: AgentContextStatus, color: bool) -> str:
    """Agent name plus independent runtime tags: green (active), yellow (stale).

    Both can appear together: compaction can leave a stale measurement while the next
    run is already in flight.
    """
    tags = []
    if status.active:
        tags.append(f"{GREEN} (active){RESET}" if color else " (active)")
    if status.stale:
        tags.append(f"{YELLOW} (stale){RESET}" if color else " (stale)")
    return status.name + "".join(tags)


def render_dashboard(
    statuses: Sequence[AgentContextStatus],
    width: int = 80,
    color: bool = True,
    max_width: int | None = None,
) -> str:
    """Render one full dashboard frame (all agents) as a string.

    `width` is the bar's target width — where the scale sits and where most frames end.
    `max_width` is the hard ceiling for any line, defaulting to `width`; passing the
    terminal's width lets a bar overrun its target into the spare columns instead of being
    cut the moment it passes the budget. Nothing may exceed `max_width`, because the frame
    is redrawn in place with cursor-home and a wrapped line would desynchronise it.
    """
    limit = max_width if max_width is not None else width
    inner = width - 2
    frames: list[str] = []
    for status in statuses:
        frames.append(_render_name_line(status, color))
        frames.append(_render_bar(status, inner, color))
        frames.append(" " + _render_annotations(status, color))
        frames.append("")
    for footer in (FOOTER, FOOTER_STALE):
        for line in wrap_to_width(footer, width):
            frames.append(f"{DIM}{line}{RESET}" if color else line)
    return "\n".join(vanish_beyond(line, limit) for line in frames)
