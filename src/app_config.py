"""Application configuration loaded from config.toml at server startup.

All settings are optional. The file is auto-generated with helpful comments
on first startup if it does not exist.

Usage:
    from app_config import get_app_config
    cfg = get_app_config()          # returns a deep copy of the loaded config
    cfg.tz_zone                     # ZoneInfo for the configured timezone
    cfg.per_model_routing_settings  # dict keyed by full model name

The config is loaded lazily on the first call to get_app_config() and cached
for the lifetime of the process. A broken config.toml fails loudly at first
call, which the server lifespan triggers at startup.
"""
import logging
import os
import tomllib
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator, with_config
from pydantic_ai.models.openrouter import OpenRouterProviderConfig

from common.validation import validate_model_name

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_CONTENT = """\
# Agent-Home configuration file
# All settings are optional. This file was auto-generated on first startup.
# Settings described below.

# **Server timezone (IANA zone name). Defaults to UTC.**
# See https://en.wikipedia.org/wiki/List_of_tz_database_time_zones for valid names.
# Legacy fixed-offset zones (e.g. "EST") resolve without error but are wrong
# half the year due to DST — IANA names are strongly preferred.
# timezone = "America/New_York"

# **OpenRouter per-model provider routing.**
# Controls which upstream providers OpenRouter uses for each model.
# Models not listed here use OpenRouter's default routing.
#
# Key format: full model name as entered in agent configs (provider:vendor/model).
#   e.g. for model "openrouter:anthropic/claude-opus-4.5", use:
#   [per_model_routing_settings."openrouter:anthropic/claude-opus-4.5"]
#
# Accepted fields are those of OpenRouter's Provider Preferences object —
# see https://openrouter.ai/docs/features/provider-routing for the full list
# and what each field does. The corresponding pydantic-ai type is
# pydantic_ai.models.openrouter.OpenRouterProviderConfig.
# Misspelled or unknown fields are rejected at startup.
#
# [per_model_routing_settings."openrouter:anthropic/claude-opus-4.5"]
# order = ["amazon-bedrock", "anthropic"]
# allow_fallbacks = false
# data_collection = "deny"  # "allow" or "deny"
"""


@with_config(ConfigDict(extra="forbid"))
class StrictOpenRouterProviderConfig(OpenRouterProviderConfig, total=False):
    """OpenRouter provider routing settings for a single model.

    Subclasses pydantic-ai's OpenRouterProviderConfig with extra="forbid" so
    misspelled keys in config.toml raise a validation error rather than being
    silently ignored.
    """


class AppConfig(BaseModel, frozen=True, extra="forbid"):
    """Application configuration. Instances are immutable; get_app_config() returns
    a deep copy so callers cannot affect the cached original.
    Intended to be constructed from output of tomllib.load()

    We could consider making this mutable if consumers need to mutate their copy for
    some reason as that is fine with the deep_copy. But we'll leave as is until need arises.
    """

    timezone: str = "UTC"
    per_model_routing_settings: dict[str, StrictOpenRouterProviderConfig] = {}

    @field_validator("timezone")
    @classmethod
    def _validate_timezone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(
                f"Invalid timezone {v!r} in config.toml — use an IANA zone name "
                f"(e.g. 'America/New_York'). See: "
                f"https://en.wikipedia.org/wiki/List_of_tz_database_time_zones"
            )
        return v

    @model_validator(mode="before")
    @classmethod
    def _validate_routing_keys(cls, data: object) -> object:
        if not isinstance(data, dict):
            # Not a dict — nothing for us to validate, Pydantic will handle it
            return data
        routing = data.get("per_model_routing_settings", {})
        if isinstance(routing, dict):
            for key in routing:
                try:
                    validate_model_name(key)
                except ValueError as e:
                    raise ValueError(
                        f"Invalid model name {key!r} in per_model_routing_settings: {e}"
                    ) from e
            # StrictOpenRouterProviderConfig will validate the fields of each entry in per_model_routing_settings
        return data

    @property
    def tz_zone(self) -> ZoneInfo:
        """Resolved ZoneInfo for the configured timezone."""
        # Valid because the validator passed.
        return ZoneInfo(self.timezone)


def get_data_path() -> Path:
    """Return the data directory named by AGENT_HOME_DATA_PATH.

    db.sqlite and config.toml both live there. Raises if the variable is unset —
    the server has nowhere to put its state without it.
    """
    configured = os.environ.get("AGENT_HOME_DATA_PATH")
    if configured is None:
        raise RuntimeError(
            "AGENT_HOME_DATA_PATH env var is required. "
            "Set it to the directory where Agent Home should store its data "
            "(db.sqlite and config.toml will be created there if they do not already exist)."
        )
    return Path(configured)


def _load_config_from_path(config_path: Path) -> AppConfig:
    """Read and validate a config file. Used by _load_config() and by tests.

    Missing file: auto-generate a commented default and return AppConfig() defaults.
    Present but invalid TOML: raise RuntimeError with the path and parse error.
    Present but wrong types/values: raise RuntimeError with the validation error.
    """
    if not config_path.exists():
        logger.info("No config.toml found at %s — creating default", config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(_DEFAULT_CONFIG_CONTENT, encoding="utf-8")
        return AppConfig()

    try:
        with open(config_path, "rb") as f:
            raw = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise RuntimeError(f"Failed to parse config file at {config_path}: {e}") from e

    try:
        return AppConfig.model_validate(raw)
    except ValidationError as e:
        raise RuntimeError(f"Invalid configuration in {config_path}: {e}") from e


@cache
def _load_config() -> AppConfig:
    """Load and cache the application config. Runs at most once per process.

    Reads config.toml from get_data_path(). Fails loudly if the data directory is not
    configured or the config file is invalid — the server lifespan calls this at
    startup so a broken config never reaches a running server.
    """
    return _load_config_from_path(get_data_path() / "config.toml")


def get_app_config() -> AppConfig:
    """Return a deep copy of the loaded application configuration.

    Loads and caches the config on first call; subsequent calls return a fresh
    deep copy of the cached instance. If callers mutate their copy, it will not
    affect app state. However, the returned obj is frozen (but has mutable fields).
    """
    return _load_config().model_copy(deep=True)
