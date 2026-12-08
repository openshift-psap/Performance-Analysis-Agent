"""Model-specific response timeout policy tests."""

from psap_agent.src.core.response_timeout import get_agent_response_timeout_seconds


def test_argon_uses_at_least_fifteen_minutes():
    assert get_agent_response_timeout_seconds("gemini-4-argon", 600, 900, 840) == 900
    assert get_agent_response_timeout_seconds("Gemini-4-Argon-preview", 600, 900, 840) == 900


def test_neon_uses_its_own_timeout():
    assert get_agent_response_timeout_seconds("gemini-4-neon", 600, 750, 900) == 900
    assert (
        get_agent_response_timeout_seconds(" Models/Gemini-4-Neon ", 600, 900, 1020)
        == 1020
    )


def test_other_models_keep_the_configured_timeout():
    assert get_agent_response_timeout_seconds("gemini-4-hydrogen", 600, 900, 900) == 600
    assert get_agent_response_timeout_seconds("gemini-3.8-flash", 600, 900, 900) == 600
    assert get_agent_response_timeout_seconds("openai:gpt-6-luna", 600, 900, 900) == 600


def test_model_minimums_preserve_a_larger_global_timeout():
    assert get_agent_response_timeout_seconds("gemini-4-argon", 1200, 900, 900) == 1200
    assert get_agent_response_timeout_seconds("gemini-4-neon", 1200, 900, 900) == 1200
