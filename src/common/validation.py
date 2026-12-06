"""Shared model-name validation utilities.

Used by both app_config (validating config.toml keys) and agent.types
(validating AgentConfig.model_name). Lives here so neither layer depends
on the other.
"""
from pydantic_ai.models import parse_model_id
from pydantic_ai.providers import infer_provider_class


def validate_model_name(model_name: str) -> str:
    """Validate a model name string via pydantic-ai's provider registry.

    Uses parse_model_id + infer_provider_class to check the provider is known
    WITHOUT instantiating it — no API keys required. This makes validation safe
    for standalone DB readers (integrity checker, CLI tools, migration scripts).

    Accepts 'provider:model' format (e.g. 'anthropic:claude-haiku-4-5', 'openrouter:anthropic/claude-opus-4.5').
    Bare names are not supported (pydantic-ai 2.x dropped legacy resolution).

    Full instantiation (which requires API keys) happens naturally in
    factory._build_model_settings when the agent actually runs.

    Returns the name unchanged.
    """
    if not model_name.strip():
        raise ValueError("model_name cannot be empty")
    provider, model = parse_model_id(model_name)
    if provider is None:
        raise ValueError(f"Unknown model {model_name!r}: no provider prefix and no recognized model prefix")
    try:
        infer_provider_class(provider)
    except ValueError as e:
        raise ValueError(f"Invalid model_name {model_name!r}: {e}") from e
    if not model.strip():
        raise ValueError("model_name model part cannot be empty")
    return model_name
