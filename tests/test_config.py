"""Tests for config.py — config.toml generation, parsing, validation and lookups.

The module-level `config` global is assigned by the server lifespan; these tests exercise
`load_config` and the model classes directly, which is where the branches live.
"""

import tomllib
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

import config as app_config
from config import AppConfig, OpenRouterConfig, OpenRouterModelConfig, load_config


def _write(tmp_path: Path, content: str) -> Path:
    config_path = tmp_path / "config.toml"
    config_path.write_text(content)
    return config_path


class TestLoadConfig:
    def test_missing_file_is_generated_with_comments(self, tmp_path: Path):
        config_path = tmp_path / "config.toml"

        loaded = load_config(config_path)

        assert loaded == AppConfig()
        assert config_path.exists()
        generated = config_path.read_text()
        assert generated.startswith("# Agent Home configuration file")
        assert "[openrouter.models." in generated, "the commented example must survive"
        # Every setting in the generated file is commented out, so a first run sees defaults.
        assert tomllib.loads(generated) == {}

    def test_missing_file_in_missing_directory_creates_both(self, tmp_path: Path):
        """A fresh data directory is the first-startup case: the directory may not exist.

        Without the mkdir this raises FileNotFoundError instead of generating the file.
        """
        config_path = tmp_path / "data" / "config.toml"
        assert not config_path.parent.exists()

        loaded = load_config(config_path)

        assert loaded == AppConfig()
        assert config_path.is_file()

    def test_reads_timezone_and_per_model_routing(self, tmp_path: Path):
        config_path = _write(
            tmp_path,
            'timezone = "America/New_York"\n'
            "\n"
            '[openrouter.models."anthropic/claude-opus-4.5"]\n'
            'order = ["amazon-bedrock"]\n'
            "allow_fallbacks = false\n",
        )

        loaded = load_config(config_path)

        assert loaded.timezone == "America/New_York"
        assert loaded.tz_zone == ZoneInfo("America/New_York")
        assert loaded.openrouter.models == {
            "anthropic/claude-opus-4.5": OpenRouterModelConfig(
                order=["amazon-bedrock"], allow_fallbacks=False
            )
        }

    def test_invalid_toml_names_the_path(self, tmp_path: Path):
        config_path = _write(tmp_path, "timezone = [unclosed\n")

        with pytest.raises(RuntimeError) as exc:
            load_config(config_path)

        message = str(exc.value)
        assert "Failed to parse config file" in message
        assert str(config_path) in message

    def test_invalid_timezone_is_rejected_at_load(self, tmp_path: Path):
        """A bad zone fails startup rather than falling back to UTC.

        The config file is validated once, so a typo can only surface at boot — where a
        loud failure is cheaper than silently-wrong timestamps in every prompt.
        """
        config_path = _write(tmp_path, 'timezone = "Not/AZone"\n')

        with pytest.raises(RuntimeError) as exc:
            load_config(config_path)

        message = str(exc.value)
        assert str(config_path) in message
        assert "Not/AZone" in message
        assert "IANA" in message

    @pytest.mark.parametrize(
        "content, match",
        [
            pytest.param(
                '[openrouter.models."z-ai/glm"]\norder = "amazon-bedrock"\n',
                "order",
                id="order-must-be-a-list",
            ),
            pytest.param(
                '[openrouter.models."z-ai/glm"]\nallow_fallbacks = [1, 2]\n',
                "allow_fallbacks",
                id="allow_fallbacks-must-be-a-bool-or-null",
            ),
        ],
    )
    def test_wrong_type_raises_runtime_error(self, tmp_path: Path, content: str, match: str):
        """Wrong field types fail with RuntimeError naming the config file."""
        config_path = _write(tmp_path, content)

        with pytest.raises(RuntimeError) as exc:
            load_config(config_path)

        message = str(exc.value)
        assert str(config_path) in message

    def test_load_config_does_not_touch_the_module_global(self, tmp_path: Path):
        """Only the lifespan assigns `config`; load_config just builds one.

        Keeps a stray load from clobbering the global that tests (and the running server)
        have installed.
        """
        before = app_config.config

        load_config(tmp_path / "config.toml")

        assert app_config.config is before


class TestAppConfig:
    def test_defaults(self):
        cfg = AppConfig()

        assert cfg.timezone == "UTC"
        assert cfg.tz_zone == ZoneInfo("UTC")
        assert cfg.openrouter.models == {}

    def test_legacy_fixed_offset_zone_is_accepted(self):
        """'EST' resolves with no DST — the documented footgun, recommended against
        rather than rejected: rejecting would also reject zones a valid IANA name
        looks like."""
        assert AppConfig(timezone="EST").tz_zone == ZoneInfo("EST")


class TestOpenRouterModelLookup:
    @pytest.fixture
    def openrouter(self) -> OpenRouterConfig:
        return OpenRouterConfig(
            models={"anthropic/claude-opus-4.5": OpenRouterModelConfig(order=["amazon-bedrock"])}
        )

    def test_lookup_strips_the_provider_prefix(self, openrouter: OpenRouterConfig):
        """Callers pass AgentConfig.model_name straight through, so the prefix goes here."""
        found = openrouter.get_model_config("openrouter:anthropic/claude-opus-4.5")

        assert found == OpenRouterModelConfig(order=["amazon-bedrock"])

    def test_lookup_accepts_an_unprefixed_name(self, openrouter: OpenRouterConfig):
        assert openrouter.get_model_config("anthropic/claude-opus-4.5") == OpenRouterModelConfig(
            order=["amazon-bedrock"]
        )

    def test_unlisted_model_is_none(self, openrouter: OpenRouterConfig):
        """None means 'no opinion' — the caller falls back to OpenRouter's own routing."""
        assert openrouter.get_model_config("openrouter:z-ai/glm-5.4") is None


class TestAsProviderConfig:
    @pytest.mark.parametrize(
        "model_config, expected",
        [
            pytest.param(OpenRouterModelConfig(), {}, id="defaults-omit-everything"),
            pytest.param(
                OpenRouterModelConfig(order=["anthropic", "amazon-bedrock"]),
                {"order": ["anthropic", "amazon-bedrock"]},
                id="order-only",
            ),
            pytest.param(
                OpenRouterModelConfig(allow_fallbacks=False),
                {"allow_fallbacks": False},
                id="fallbacks-only",
            ),
            pytest.param(
                OpenRouterModelConfig(order=["anthropic"], allow_fallbacks=True),
                {"order": ["anthropic"], "allow_fallbacks": True},
                id="both",
            ),
        ],
    )
    def test_builds_the_provider_dict(self, model_config: OpenRouterModelConfig, expected: dict):
        """Unset values are omitted rather than sent as nulls: absent keys leave
        OpenRouter's account-level defaults in force, which is the intent."""
        assert model_config.as_provider_config() == expected
