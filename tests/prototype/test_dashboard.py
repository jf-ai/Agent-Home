"""Headless tests for the prototype dashboard: fetcher mapping and renderer geometry.

The TUI/loop shell is exercised by James live; these tests cover the pure pieces so the
estimation pipeline and bar math are verified without a terminal.
"""
import httpx
import pytest

from prototype.dashboard.fetcher import fetch_dashboard_statuses, status_from_payload
from prototype.dashboard.runner import _poll_once
from prototype.dashboard.render import render_dashboard, vanish_beyond, wrap_to_width
from prototype.dashboard.types import AgentContextStatus


def _payload(**overrides) -> dict:
    """One /agents/status item, shaped as the server returns it."""
    defaults = dict(
        id="agent-1",
        name="Opus",
        total_tokens=11000,
        sys_prompt_bytes=8000,
        tool_defs_bytes=4000,
        soft_compaction_limit=50000,
        stale=False,
        active=False,
    )
    return {**defaults, **overrides}


class TestStatusFromPayload:
    """bytes→token estimation and the provider-anchored message residual."""

    def test_estimates_and_message_residual(self):
        status = status_from_payload(_payload())

        assert status.sys_tokens == 2000  # 8000 bytes / 4
        assert status.tool_tokens == 1000  # 4000 bytes / 4
        assert status.total_tokens == 11000  # exact, provider-reported
        assert status.msg_tokens == 8000  # 11000 - 2000 - 1000
        assert status.soft_limit == 50000
        assert (status.active, status.stale) == (False, False)

    def test_no_response_yet_reports_unknown_not_zero(self):
        """Nothing measured yet — no messages, or only unmeasured rows: unknown, not zeros."""
        status = status_from_payload(
            _payload(total_tokens=None, sys_prompt_bytes=None, tool_defs_bytes=None)
        )

        assert (status.total_tokens, status.msg_tokens, status.sys_tokens, status.tool_tokens) == (
            None,
            None,
            None,
            None,
        )

    def test_message_residual_clamps_at_zero(self):
        """Estimation error can push the estimated overhead past the provider total.

        bytes/4 overestimates dense JSON (tool schemas) against real tokenization, so on a
        small context the residual goes negative — a display artefact, clamped to 0.
        """
        status = status_from_payload(
            _payload(total_tokens=5000, sys_prompt_bytes=32000, tool_defs_bytes=4000)
        )

        assert (status.sys_tokens, status.tool_tokens) == (8000, 1000)
        assert status.msg_tokens == 0

    def test_runtime_flags_pass_through(self):
        status = status_from_payload(_payload(active=True, stale=True))

        assert (status.active, status.stale) == (True, True)


@pytest.mark.asyncio
async def test_fetch_dashboard_statuses_makes_one_request_for_all_agents():
    """Regression guard: a single route, not a per-agent fan-out."""
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        return httpx.Response(200, json=[_payload(), _payload(id="agent-2", name="Sonnet")])

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")
    try:
        statuses = await fetch_dashboard_statuses(client)
    finally:
        await client.aclose()

    assert [status.name for status in statuses] == ["Opus", "Sonnet"]
    assert requested == ["/agents/status"]


def _status(**overrides) -> AgentContextStatus:
    defaults = dict(
        name="test-agent",
        tool_tokens=1000,
        sys_tokens=2000,
        msg_tokens=3000,
        total_tokens=6000,
        soft_limit=8000,
    )
    return AgentContextStatus(**{**defaults, **overrides})


class TestRenderDashboard:
    def test_bar_geometry_nocolor(self):
        """Segments render proportionally in tools/sys/msgs order; marker at soft limit."""
        # scale = soft_limit 8000 * 1.1 = 8800 (pinned to the budget, not to usage); inner = 58
        # tools: 1000/8800*58 = 6, sys: 2000/8800*58 = 13, msgs: 6000/8800*58-19 = 20
        # marker: 8000/8800*58 = 52
        frame = render_dashboard([_status()], width=60, color=False)
        lines = frame.splitlines()
        assert lines[0] == "test-agent"
        bar = lines[1]
        assert bar.startswith("[") and bar.endswith("]")
        inner = bar[1:-1]
        assert len(inner) == 58
        assert inner.startswith("/" * 6)
        assert inner[6:19] == "-" * 13
        assert inner[19:39] == "#" * 20
        assert inner[39:52] == " " * 13
        assert inner[52] == "|"

    def test_the_marker_is_drawn_even_when_the_fill_passes_it(self):
        """It marks a position, like ']' marks the end of the budget — losing it once you
        are over budget hides the very boundary you want to see yourself past."""
        frame = render_dashboard(
            [_status(total_tokens=4200, msg_tokens=3000, soft_limit=4000)], width=60, color=False
        )
        bar = frame.splitlines()[1]

        # scale = 4000*1.1 = 4400, inner = 58, marker col = int(4000/4400*58) = 52
        assert bar[1 + 52] == "|"
        assert bar.count("|") == 1

    def test_the_marker_sits_at_its_column_when_the_fill_is_short(self):
        bar = render_dashboard([_status(total_tokens=1000, soft_limit=8000)], width=60, color=False).splitlines()[1]

        assert bar[1 + 52] == "|"

    def test_scale_is_pinned_to_the_soft_limit_so_overflow_reads_as_overflow(self):
        """A scale that grew with usage would draw a 2x overrun and a 4x overrun differently
        (each rescaling to itself). Pinned, both saturate identically — the magnitude is
        then the annotation's job, not the bar's."""
        two_x = render_dashboard([_status(total_tokens=8000, soft_limit=4000)], width=60, color=False).splitlines()[1]
        four_x = render_dashboard([_status(total_tokens=16000, soft_limit=4000)], width=60, color=False).splitlines()[1]

        assert two_x == four_x
        assert len(two_x) == 60          # clamped to the frame, so it cannot wrap
        assert "  " not in two_x[1:-1]   # saturated: no empty cells left

    def test_a_bar_at_its_limit_still_shows_headroom(self):
        """Pinning is what keeps the healthy case readable: at the soft limit the bar is
        nearly full but not saturated."""
        bar = render_dashboard([_status(total_tokens=4000, soft_limit=4000)], width=60, color=False).splitlines()[1]

        assert len(bar) == 60
        assert "  " in bar[1:-1]

    def test_overflow_is_clipped_at_the_frame_edge_rather_than_wrapped(self):
        """The fill does continue past ']', but the frame is clamped to the terminal width,
        so what survives is a saturated bar: ']' at the edge, nothing wrapped.

        The alternative — letting the line grow — was rejected because a wrapped line makes
        the in-place redraw desynchronise (see vanish_beyond)."""
        bar = render_dashboard(
            [_status(total_tokens=8800, msg_tokens=6000, soft_limit=4000)], width=60, color=False
        ).splitlines()[1]

        assert len(bar) == 60
        assert bar.endswith("]")
        assert "  " not in bar[1:-1]

    def test_overflow_runs_into_the_spare_terminal_columns(self):
        """Wide window: the bar targets 60 but may draw past its ']' into the extra room."""
        bar = render_dashboard(
            [_status(total_tokens=8800, msg_tokens=6000, soft_limit=4000)],
            width=60, color=False, max_width=90,
        ).splitlines()[1]

        assert "] " not in bar                  # the ']' is inside a continuous bar
        assert 60 < len(bar) <= 90

    def test_overflow_is_capped_at_the_window_edge(self):
        """However far over budget, nothing may pass the terminal's last column."""
        bar = render_dashboard(
            [_status(total_tokens=80000, soft_limit=4000)], width=60, color=False, max_width=70
        ).splitlines()[1]

        assert len(bar) == 70

    def test_no_usage_data_placeholder(self):
        frame = render_dashboard(
            [_status(total_tokens=None, msg_tokens=None, tool_tokens=None, sys_tokens=None)],
            width=60,
            color=False,
        )
        assert "no usage data yet" in frame

    def test_color_mode_uses_ansi_and_block_chars(self):
        frame = render_dashboard([_status()], width=60, color=True)
        assert "\x1b[96m" in frame  # tools color
        assert "\x1b[94m" in frame  # msgs color
        assert "█" in frame
        assert "/" not in frame.splitlines()[1]  # symbols replaced by blocks

    def test_annotation_labels_tinted_with_segment_colors(self):
        """Each segment's numeric label shares its bar region's color (hue = link)."""
        frame = render_dashboard([_status()], width=60, color=True)
        ann = frame.splitlines()[2]
        assert "\x1b[96mtools=1.0k\x1b[0m" in ann
        assert "\x1b[38;5;128msys=2.0k\x1b[0m" in ann
        assert "\x1b[94mmsgs=3.0k\x1b[0m" in ann
        assert "total=6.0k" in ann  # total has no segment color
        assert "\x1b[38;5;208m| soft=8.0k\x1b[0m" in ann  # marker color, as before

    def test_annotations_line_has_numbers(self):
        frame = render_dashboard([_status()], width=60, color=False)
        ann = frame.splitlines()[2]
        assert "tools=1.0k" in ann
        assert "sys=2.0k" in ann
        assert "msgs=3.0k" in ann
        assert "total=6.0k" in ann
        assert "soft=8.0k" in ann

    @pytest.mark.parametrize("width", [40, 60, 100])
    def test_footer_appears_once_per_frame(self, width):
        """The estimation disclaimer renders once for the whole frame, not per agent —
        wrapped to the frame width rather than truncated, so it stays readable narrow."""
        frame = render_dashboard([_status(), _status(name="second")], width=width, color=False)

        flattened = " ".join(frame.split())   # undo the word-wrap before counting
        assert flattened.count("bytes/4 estimates") == 1
        assert flattened.count("clears at the next response") == 1
        assert all(len(line) <= width for line in frame.splitlines())

    def test_active_tag_renders_next_to_name(self):
        """Active agents get a green ' (active)' tag; inactive get nothing."""
        frame = render_dashboard([_status(active=True), _status(name="idle-agent")], width=60, color=True)
        lines = frame.splitlines()
        assert "test-agent\x1b[92m (active)\x1b[0m" == lines[0]
        assert lines[4] == "idle-agent"  # next agent's name line, no tag

    def test_stale_tag_is_yellow_and_independent_of_active(self):
        """A compacted agent can be stale and running at once: both tags, both colors."""
        frame = render_dashboard(
            [_status(stale=True), _status(name="both", active=True, stale=True)],
            width=60,
            color=True,
        )
        lines = frame.splitlines()
        assert lines[0] == "test-agent\x1b[93m (stale)\x1b[0m"
        assert lines[4] == "both\x1b[92m (active)\x1b[0m\x1b[93m (stale)\x1b[0m"


class TestVanishBeyond:
    """The clamp measures display columns, not code points — its whole job is to keep one
    printed line on one terminal row, and a wide character occupies two of them."""

    def test_wide_characters_are_clamped_at_the_column_limit_not_the_code_point_limit(self):
        assert vanish_beyond("狐" * 10 + " Agent", 12) == "狐" * 6

    def test_a_wide_character_is_dropped_whole_rather_than_split_across_the_limit(self):
        assert vanish_beyond("狐" * 3, 3) == "狐"

    def test_combining_marks_take_no_columns_and_stay_with_their_base(self):
        assert vanish_beyond("e\u0301x", 2) == "e\u0301x"
        assert vanish_beyond("e\u0301x", 1) == "e\u0301"

    def test_a_wide_name_is_cut_to_the_frame_ceiling(self):
        frame = render_dashboard([_status(name="狐" * 40)], width=30, color=False, max_width=30)

        assert frame.splitlines()[0] == "狐" * 15

    def test_wrap_to_width_measures_the_same_columns(self):
        assert wrap_to_width("ab 狐狐 ab", 8) == ["ab 狐狐", "ab"]  # 10 columns, not 8


class TestPollOnceErrorReporting:
    """A monitor must print failures rather than swallow them — and stay alive doing it."""

    @staticmethod
    def _client(handler) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")

    async def test_server_error_prints_status_and_server_detail(self):
        """A 500 from /agents/status names the offending agent in `detail` — show it."""
        client = self._client(
            lambda request: httpx.Response(
                500, json={"detail": "RuntimeError: Agent 'abc' has a message referencing a missing snapshot"}
            )
        )
        try:
            statuses, message = await _poll_once(client, width=60, color=False, max_width=60)
        finally:
            await client.aclose()

        assert statuses is None
        assert message.startswith("server error 500: ")
        assert "missing snapshot" in message

    async def test_unexpected_payload_is_reported_not_raised(self):
        """Contract drift (missing fields) must be visible, not a silent blank frame."""
        client = self._client(lambda request: httpx.Response(200, json=[{"name": "Opus"}]))
        try:
            statuses, message = await _poll_once(client, width=60, color=False, max_width=60)
        finally:
            await client.aclose()

        assert statuses is None
        assert message.startswith("unexpected status response: ValidationError: ")
        assert "soft_compaction_limit" in message  # names the missing field, not just the failure

    async def test_connection_failure_is_reported(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        client = self._client(handler)
        try:
            statuses, message = await _poll_once(client, width=60, color=False, max_width=60)
        finally:
            await client.aclose()

        assert statuses is None
        assert message == "server unreachable: ConnectError: connection refused"
