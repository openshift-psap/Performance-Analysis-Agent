"""Tests for provider-aware chat model routing."""

import sys
from types import ModuleType

import pytest
from langchain_core.messages import HumanMessage

from psap_agent.src.core import gemini_stream_retry, model_factory
from psap_agent.src.core.exceptions.exceptions import AppException


def test_get_model_provider_preserves_existing_model_names():
    assert model_factory.get_model_provider("gemini-3.8-flash") == "gemini"
    assert model_factory.get_model_provider("gemini-4-argon") == "gemini"
    assert model_factory.get_model_provider("claude-sonnet-4-6") == "claude"


def test_gemini_4_uses_implicit_caching():
    for model in ("gemini-4-argon", "gemini-4-hydrogen", "gemini-4-neon"):
        assert not model_factory.supports_explicit_gemini_cache(model)
    assert model_factory.supports_explicit_gemini_cache("gemini-3.8-flash")


def test_get_model_provider_detects_openai_prefix_and_common_model_ids():
    assert model_factory.get_model_provider("openai:gpt-5.6") == "openai"
    assert model_factory.get_model_provider("gpt-5.6") == "openai"
    assert model_factory.get_model_provider("o4-mini") == "openai"


def test_openai_model_requires_api_key(monkeypatch):
    monkeypatch.setattr(model_factory.settings, "OPENAI_API_KEY", None)

    with pytest.raises(AppException, match="OPENAI_API_KEY"):
        model_factory.create_chat_model("openai:gpt-5.6")


def test_openai_model_strips_provider_prefix(monkeypatch):
    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_module = ModuleType("langchain_openai")
    fake_module.ChatOpenAI = FakeChatOpenAI
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_module)
    monkeypatch.setattr(model_factory.settings, "OPENAI_API_KEY", "test-openai-key")

    model = model_factory.create_chat_model("openai:gpt-5.6", temperature=0.0)

    assert model.kwargs == {"model": "gpt-5.6", "api_key": "test-openai-key"}


def test_gpt6_openai_model_uses_responses_api_with_reasoning_effort(monkeypatch):
    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_module = ModuleType("langchain_openai")
    fake_module.ChatOpenAI = FakeChatOpenAI
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_module)
    monkeypatch.setattr(model_factory.settings, "OPENAI_API_KEY", "test-openai-key")

    model = model_factory.create_chat_model(
        "openai:gpt-6-luna", reasoning_effort="xhigh"
    )

    assert model.kwargs == {
        "model": "gpt-6-luna",
        "api_key": "test-openai-key",
        "reasoning": {"effort": "xhigh"},
        "use_responses_api": True,
    }


def test_gpt6_openai_model_uses_responses_api_at_default_effort(monkeypatch):
    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_module = ModuleType("langchain_openai")
    fake_module.ChatOpenAI = FakeChatOpenAI
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_module)
    monkeypatch.setattr(model_factory.settings, "OPENAI_API_KEY", "test-openai-key")

    model = model_factory.create_chat_model("openai:gpt-6-sol")

    assert model.kwargs == {
        "model": "gpt-6-sol",
        "api_key": "test-openai-key",
        "use_responses_api": True,
    }


def test_openai_model_requires_a_model_id(monkeypatch):
    monkeypatch.setattr(model_factory.settings, "OPENAI_API_KEY", "test-openai-key")

    with pytest.raises(AppException, match="model ID"):
        model_factory.create_chat_model("openai:")


@pytest.mark.parametrize(
    ("model_id", "expected_output_tokens"),
    [
        ("gemini-4-argon", 32768),
        ("gemini-4-hydrogen", 16384),
        ("gemini-4-neon", 16384),
    ],
)
def test_gemini_4_omits_temperature(monkeypatch, model_id, expected_output_tokens):
    class FakeChatGoogleGenerativeAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(
        gemini_stream_retry, "RetryingGeminiChatModel", FakeChatGoogleGenerativeAI
    )

    model = model_factory.create_chat_model(
        model_id, temperature=0.0, max_output_tokens=16384
    )

    assert model.kwargs == {
        "model": model_id,
        "max_output_tokens": expected_output_tokens,
    }


def test_gemini_4_argon_rejects_explicit_cached_content():
    with pytest.raises(AppException, match="does not support explicit cached content"):
        model_factory.create_chat_model(
            "gemini-4-argon", cached_content="cached-content-id"
        )


@pytest.mark.parametrize("model_id", ["gemini-4-argon", "gemini-4-neon"])
@pytest.mark.parametrize("thinking_level", [None, "low", "medium", "high"])
def test_gemini_thinking_level_reaches_sdk(monkeypatch, model_id, thinking_level):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    model = model_factory.create_chat_model(model_id, thinking_level=thinking_level)
    config = model._prepare_request([HumanMessage(content="Analyze")])["config"]

    if thinking_level is None:
        assert config.thinking_config is None
    else:
        assert config.thinking_config.thinking_level.value == thinking_level.upper()
