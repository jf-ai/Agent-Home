"""Tests for app_config.py — config.toml generation, parsing, validation and caching.

`_load_config_from_path` is the uncached reader these tests drive directly; `_load_config` is the
cached wrapper the server uses, and `get_app_config` hands out deep copies of its result.
"""

import json
import tomllib
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from app_config import (
    AppConfig,
    _DEFAULT_CONFIG_CONTENT,
    _load_config,
    _load_config_from_path,
    StrictOpenRouterProviderConfig,
    get_app_config,
)

# Full model names as agent configs spell them — the same string a config.toml key takes.
OPUS_MODEL = "openrouter:anthropic/claude-opus-4.5"
GLM_MODEL = "openrouter:z-ai/glm-5.3"


def _write(tmp_path: Path, content: str) -> Path:
    config_path = tmp_path / "config.toml"
    config_path.write_text(content)
    return config_path


def _convert_config_to_toml(
    *,
    timezone: str | None = None,
    routing: dict[str, StrictOpenRouterProviderConfig] | None = None,
) -> str:
    """Write config data as a config.toml body: only the parts you name appear.

    Takes the data rather than an AppConfig so nothing is serialised back out of the
    model: an AppConfig always carries its defaults (a timezone, an empty routing dict),
    so rendering one would make the file say more than the test meant to state.
    """
    lines = []
    if timezone is not None:
        lines.append(f"timezone = {json.dumps(timezone)}\n")
    for model_name, settings in (routing or {}).items():
        lines.append(f'\n[per_model_routing_settings."{model_name}"]\n')
        for field, value in settings.items():
            # Every value used here (string, list of strings, bool) is JSON-compatible,
            # and JSON's encoding of those happens to be valid TOML.
            lines.append(f"{field} = {json.dumps(value)}\n")
    return "".join(lines)


class TestLoadConfig:
    def test_missing_file_is_generated_with_comments(self, tmp_path: Path):
        config_path = tmp_path / "config.toml"

        loaded = _load_config_from_path(config_path)

        assert loaded == AppConfig()
        assert config_path.exists()
        file_content = config_path.read_text()
        assert file_content == _DEFAULT_CONFIG_CONTENT
        # Every setting in the generated file is commented out, so a first run sees defaults.
        assert tomllib.loads(file_content) == {}

    def test_missing_file_in_missing_directory_creates_both(self, tmp_path: Path):
        """A fresh data directory is the first-startup case: the directory may not exist.

        Without the mkdir this raises FileNotFoundError instead of generating the file.
        """
        config_path = tmp_path / "data" / "config.toml"
        assert not config_path.parent.exists()

        loaded = _load_config_from_path(config_path)

        assert loaded == AppConfig()
        assert config_path.is_file()

    def test_reads_timezone_and_per_model_routing(self, tmp_path: Path):
        timezone = "America/New_York"
        # Keys are full model names — the same string an agent's model_name holds, so the
        # lookup in _build_model_settings needs no prefix surgery.
        routing: dict[str, StrictOpenRouterProviderConfig] = {
            OPUS_MODEL: {"order": ["amazon-bedrock"], "allow_fallbacks": False}
        }

        loaded = _load_config_from_path(
            _write(tmp_path, _convert_config_to_toml(timezone=timezone, routing=routing))
        )

        assert loaded == AppConfig(timezone=timezone, per_model_routing_settings=routing)
        assert loaded.tz_zone == ZoneInfo(timezone)

    def test_invalid_toml_names_the_path(self, tmp_path: Path):
        config_path = _write(tmp_path, "timezone = [unclosed\n")

        with pytest.raises(RuntimeError) as exc:
            _load_config_from_path(config_path)

        message = str(exc.value)
        assert "Failed to parse config file" in message
        assert str(config_path) in message

    def test_invalid_timezone_is_rejected_at_load(self, tmp_path: Path):
        """A bad zone fails startup rather than falling back to UTC.

        The config file is validated once, so a typo can only surface at boot — where a
        loud failure is cheaper than silently-wrong timestamps in every prompt.
        """
        bad_zone = "Not/AZone"
        config_path = _write(tmp_path, f'timezone = "{bad_zone}"\n')

        with pytest.raises(RuntimeError) as exc:
            _load_config_from_path(config_path)

        message = str(exc.value)
        assert str(config_path) in message
        assert bad_zone in message
        assert "IANA" in message

    @pytest.mark.parametrize(
        "field, bad_value",
        [
            pytest.param("order", '"amazon-bedrock"', id="order-must-be-a-list"),
            pytest.param("allow_fallbacks", "[1, 2]", id="allow_fallbacks-must-be-a-bool-or-null"),
            pytest.param("ordr", '["anthropic"]', id="misspelled-key-is-refused"),
        ],
    )
    def test_wrong_config_raises_runtime_error(self, tmp_path: Path, field: str, bad_value: str):
        """Bad field types and unknown keys both fail naming the file and the field.

        The unknown-key case is what StrictOpenRouterProviderConfig's extra="forbid"
        buys: a misspelling is an error rather than a silently ignored setting.
        """
        config_path = _write(
            tmp_path, f'[per_model_routing_settings."{GLM_MODEL}"]\n{field} = {bad_value}\n'
        )

        with pytest.raises(RuntimeError) as exc:
            _load_config_from_path(config_path)

        message = str(exc.value)
        assert str(config_path) in message
        assert field in message


class TestAppConfig:
    def test_defaults(self):
        default_zone = "UTC"

        cfg = AppConfig()

        assert cfg.timezone == default_zone
        assert cfg.tz_zone == ZoneInfo(default_zone)
        assert cfg.per_model_routing_settings == {}

    def test_legacy_fixed_offset_zone_is_accepted(self):
        """'EST' resolves with no DST — the documented footgun, recommended against
        rather than rejected: rejecting would also reject a valid IANA name that
        happens to look like one."""
        fixed_offset_zone = "EST"

        assert AppConfig(timezone=fixed_offset_zone).tz_zone == ZoneInfo(fixed_offset_zone)

    def test_routing_key_must_be_a_valid_model_name(self):
        """Misspelled or provider-less keys fail at construction, not at request time.

        The key is only ever used as a dict lookup, so without this validator a typo
        would silently mean "no routing" until someone noticed the bill.
        """
        bad_key = "not-a-model"
        with pytest.raises(ValidationError) as exc:
            AppConfig(per_model_routing_settings={bad_key: {"order": ["anthropic"]}})

        message = str(exc.value)
        assert f"Invalid model name {bad_key!r}" in message
        assert "no provider prefix" in message

    def test_unknown_top_level_key_is_refused(self):
        with pytest.raises(ValidationError) as exc:
            # Deliberate misspelling — extra="forbid" is what this test is about.
            AppConfig(timezon="UTC")  # pyright: ignore[reportCallIssue]

        assert "Extra inputs are not permitted" in str(exc.value)


class TestStrictOpenRouterProviderConfig:
    """The per-model dicts reject keys OpenRouterProviderConfig does not define."""

    def test_known_keys_are_accepted(self):
        routing_settings: StrictOpenRouterProviderConfig = {
            "order": ["anthropic"],
            "allow_fallbacks": False,
        }

        cfg = AppConfig(per_model_routing_settings={GLM_MODEL: routing_settings})

        assert cfg.per_model_routing_settings[GLM_MODEL] == routing_settings

    def test_unknown_key_is_refused(self):
        bad_field = "ordr"
        with pytest.raises(ValidationError) as exc:
            # Deliberate misspelling of "order" — this is the case config.toml typos hit.
            AppConfig(
                per_model_routing_settings={GLM_MODEL: {bad_field: ["x"]}}  # pyright: ignore[reportArgumentType]
            )

        assert "Extra inputs are not permitted" in str(exc.value)
        assert bad_field in str(exc.value)


@pytest.fixture
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point the cached loader at a temp data dir and never leave the cache populated.

    Without the cache_clear in teardown, whatever this test loaded would be served to
    every later test in the process.
    """
    monkeypatch.setenv("AGENT_HOME_DATA_PATH", str(tmp_path))
    _load_config.cache_clear()
    yield tmp_path
    _load_config.cache_clear()


class TestCachedLoading:
    def test_loader_runs_once_and_returns_the_same_object(self, isolated_config: Path):
        """The cache exists so a config read happens once per process, not per request."""
        tz = "Asia/Tokyo"
        _write(isolated_config, _convert_config_to_toml(timezone=tz))

        first = _load_config()
        second = _load_config()

        assert first is second
        assert first.timezone == tz

    def test_loader_requires_the_data_path_env_var(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("AGENT_HOME_DATA_PATH", raising=False)
        _load_config.cache_clear()

        with pytest.raises(RuntimeError) as exc:
            _load_config()

        assert "AGENT_HOME_DATA_PATH env var is required" in str(exc.value)

    def test_get_app_config_returns_an_equal_but_distinct_copy(self, isolated_config: Path):
        assert get_app_config() == get_app_config()
        assert get_app_config() is not get_app_config()

    def test_mutating_a_copy_does_not_reach_later_callers(self, isolated_config: Path):
        """Callers get a deep copy, so a stray mutation cannot reconfigure the process."""
        original_order = ["anthropic"]
        _write(
            isolated_config,
            _convert_config_to_toml(routing={GLM_MODEL: {"order": original_order}}),
        )

        copy = get_app_config()
        copy.per_model_routing_settings[GLM_MODEL] = {"order": ["amazon-bedrock"]}

        assert get_app_config().per_model_routing_settings[GLM_MODEL] == {"order": original_order}
