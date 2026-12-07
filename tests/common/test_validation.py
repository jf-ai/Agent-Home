"""Tests for common/validation.py — model-name validation."""

from common.validation import validate_model_name


def test_validate_model_name_works_without_api_keys(monkeypatch):
    """Validation must not require provider API keys.

    Standalone DB readers (integrity checker, CLI tools, migration scripts)
    run outside the server environment and have no keys set. Guards against
    regression to instantiation-based validation (e.g. via infer_model),
    which crashed the integrity checker on production DBs.
    """
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "TOGETHER_API_KEY", "GROQ_API_KEY", "ZAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    # Prefixed names validate without any keys
    assert validate_model_name("anthropic:claude-haiku-4-5") == "anthropic:claude-haiku-4-5"
    assert validate_model_name("together:glm-5.3") == "together:glm-5.3"
    assert validate_model_name("zai:glm-5.3") == "zai:glm-5.3"
    assert validate_model_name("openrouter:z-ai/glm-5.3") == "openrouter:z-ai/glm-5.3"
