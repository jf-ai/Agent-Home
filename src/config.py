"""Application configuration loaded from config.toml at server startup.

All settings are optional. The file is auto-generated with helpful comments
on first startup if it does not exist.

IMPORTANT — module-level global access pattern:
    import config as app_config          # import the MODULE, not the value
    zone = app_config.config.tz_zone     # read at call time, always current

Do NOT use `from config import config` — that captures the reference at import
time and will not see the lifespan replacement.

The lifespan assigns the global once after loading the file:
    app_config.config = load_config(config_path)
"""
import logging
import tomllib
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from pydantic_ai.models import parse_model_id
from pydantic_ai.models.openrouter import OpenRouterProviderConfig

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_CONTENT = """\
# Agent Home configuration file
# All settings are optional. This file was auto-generated on first startup.

# Server timezone (IANA zone name). Defaults to UTC.
# See https://en.wikipedia.org/wiki/List_of_tz_database_time_zones for valid names.
# Legacy fixed-offset zones (e.g. "EST") resolve without error but are wrong
# half the year due to DST — IANA names are strongly preferred.
# timezone = "America/New_York"

# OpenRouter per-model provider routing.
# Controls which upstream providers OpenRouter uses for each model.
# Models not listed here use OpenRouter's default routing (cost-optimised).
#
# Key format: the part of the model name after the "openrouter:" prefix.
#   e.g. for model "openrouter:anthropic/claude-opus-4.5", use:
#   [openrouter.models."anthropic/claude-opus-4.5"]
#
# "order" is a preference, not a guarantee. By default OpenRouter will fall
# back to other providers if the preferred one is unavailable — set
# allow_fallbacks = false to prevent this.
#
# Data collection: OpenRouter's data_collection setting should be managed at
# the account level (OpenRouter dashboard → Privacy). Removing the per-request
# "deny" default means your account-level setting applies — ensure it is
# configured to your preference before using this release.
# See: https://openrouter.ai/settings/privacy
#
# [openrouter.models."anthropic/claude-opus-4.5"]
# order = ["aws-bedrock"]
# allow_fallbacks = false
"""


class OpenRouterModelConfig(BaseModel):
    """Provider routing settings for a single OpenRouter model."""

    model_config = ConfigDict(frozen=True)

    order: list[str] = []
    allow_fallbacks: bool | None = None  # None → omit from request (use OR account default)

    def as_provider_config(self) -> OpenRouterProviderConfig:
        """Build the dict suitable for OpenRouterModelSettings(openrouter_provider=...).

        Cast at the end: OpenRouterProviderConfig types `order` as a union of the provider
        slugs pydantic-ai knows about, but config.toml may name any slug OpenRouter accepts —
        newer ones exist before pydantic-ai learns them. Validating against that union would
        reject working configuration, so the value is passed through as written.
        """
        result: dict[str, object] = {}
        if self.order:
            result["order"] = self.order
        if self.allow_fallbacks is not None:
            result["allow_fallbacks"] = self.allow_fallbacks
        return cast(OpenRouterProviderConfig, result)


class OpenRouterConfig(BaseModel):
    """OpenRouter-specific configuration."""

    model_config = ConfigDict(frozen=True)

    models: dict[str, OpenRouterModelConfig] = {}

    def get_model_config(self, model_name: str) -> OpenRouterModelConfig | None:
        """Look up routing config by AgentConfig.model_name (e.g. 'openrouter:anthropic/claude-opus-4.5').

        Uses parse_model_id to strip the provider prefix — the same split the rest of the
        codebase uses (see agent/types.py).
        """
        _, model_part = parse_model_id(model_name)
        return self.models.get(model_part)


class AppConfig(BaseModel):
    """Application configuration. Top-level attributes are frozen after construction.

    Note: nested containers (e.g. openrouter.models) use pydantic's frozen semantics,
    which prevent attribute rebinding but not dict item assignment. Treat the whole
    object as read-only; the lifespan replaces it atomically rather than mutating it.
    """

    model_config = ConfigDict(frozen=True)

    timezone: str = "UTC"
    openrouter: OpenRouterConfig = OpenRouterConfig()

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(
                f"Invalid timezone {v!r} in config.toml — use an IANA zone name "
                f"(e.g. 'America/New_York'). See: "
                f"https://en.wikipedia.org/wiki/List_of_tz_database_time_zones"
            )
        return v

    @property
    def tz_zone(self) -> ZoneInfo:
        """Resolved ZoneInfo for the configured timezone. Valid because the validator passed."""
        return ZoneInfo(self.timezone)


# Module-level global — valid default (UTC, no OR pinning) at import time.
# Replaced exactly once during server lifespan with the loaded configuration.
# Always access via the module: `import config as m; m.config.tz_zone`
config: AppConfig = AppConfig()


def load_config(config_path: Path) -> AppConfig:
    """Load AppConfig from config_path.

    Missing file: auto-generate a commented default and return AppConfig() defaults.
    Present but invalid TOML: raise RuntimeError with the path and parse error.
    Present but wrong types/values: raise RuntimeError with the validation error.
    """
    if not config_path.exists():
        logger.info("No config.toml found at %s — creating default", config_path)
        # First startup against a fresh data directory: the directory is the operator's
        # declared location for state, so generate it rather than failing on the write.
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
