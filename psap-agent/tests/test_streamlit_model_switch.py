"""Tests for provider-aware conversation handling in the Streamlit UI."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

APP_PATH = Path(__file__).parents[1] / "examples" / "streamlit_app.py"
SPEC = importlib.util.spec_from_file_location("streamlit_app_under_test", APP_PATH)
assert SPEC is not None and SPEC.loader is not None
streamlit_app = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(streamlit_app)


@pytest.mark.parametrize("thinking_level", [None, "medium"])
def test_streamlit_sends_only_explicit_gemini_thinking_levels(monkeypatch, thinking_level):
    response = Mock()
    response.iter_lines.return_value = ["[DONE]"]
    post = Mock(return_value=response)
    monkeypatch.setattr(streamlit_app.requests, "post", post)
    monkeypatch.setenv("AGENT_RESPONSE_TIMEOUT_SECONDS", "600")
    monkeypatch.setenv("AGENT_NEON_RESPONSE_TIMEOUT_SECONDS", "900")

    streamlit_app.stream_agent_response(
        "Analyze", "thread", "session", "user", model="gemini-4-neon",
        thinking_level=thinking_level,
    )

    payload = post.call_args.kwargs["json"]
    assert payload["model"] == "gemini-4-neon"
    assert post.call_args.kwargs["timeout"] == 960
    if thinking_level is None:
        assert "thinking_level" not in payload
    else:
        assert payload["thinking_level"] == thinking_level


def test_provider_for_model_recognizes_openai_gemini_and_claude():
    assert streamlit_app._provider_for_model("openai:gpt-6-luna") == "openai"
    assert streamlit_app._provider_for_model("o4-mini") == "openai"
    assert streamlit_app._provider_for_model("gemini-3.8-flash") == "gemini"
    assert streamlit_app._provider_for_model("gemini-4-argon") == "gemini"
    assert streamlit_app._provider_for_model("claude-opus-4-6") == "claude"


def test_gemini_selector_defaults_to_hydrogen_and_keeps_existing_models():
    options = streamlit_app._get_model_options()

    assert next(iter(options.values())) == ("gemini-4-hydrogen", None)
    assert options["🧠 Gemini 4 Neon ▾"] == ("gemini-4-neon", None)
    assert options["⚡ Gemini 3.8 Flash ▾"] == ("gemini-3.8-flash", None)
    assert options["🧠 Gemini 4 Argon ▾"] == ("gemini-4-argon", None)


def test_stream_read_timeout_tracks_agent_pass_timeout_and_adds_cushion(monkeypatch):
    monkeypatch.delenv("AGENT_RESPONSE_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("AGENT_ARGON_RESPONSE_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("AGENT_NEON_RESPONSE_TIMEOUT_SECONDS", raising=False)
    assert streamlit_app._agent_stream_read_timeout_seconds("gemini-4-argon") == 960
    assert streamlit_app._agent_stream_read_timeout_seconds("models/gemini-4-neon") == 960
    assert streamlit_app._agent_stream_read_timeout_seconds("gemini-4-hydrogen") == 660
    assert streamlit_app._agent_stream_read_timeout_seconds("gemini-3.8-flash") == 660
    assert streamlit_app._agent_stream_read_timeout_seconds("openai:gpt-6-luna") == 660

    monkeypatch.setenv("AGENT_RESPONSE_TIMEOUT_SECONDS", "1200")
    monkeypatch.setenv("AGENT_ARGON_RESPONSE_TIMEOUT_SECONDS", "1800")
    monkeypatch.setenv("AGENT_NEON_RESPONSE_TIMEOUT_SECONDS", "1500")
    assert streamlit_app._agent_stream_read_timeout_seconds("gemini-3.8-flash") == 1260
    assert streamlit_app._agent_stream_read_timeout_seconds("gemini-4-argon") == 1860
    assert streamlit_app._agent_stream_read_timeout_seconds("gemini-4-neon") == 1560

    monkeypatch.setenv("AGENT_ARGON_RESPONSE_TIMEOUT_SECONDS", "invalid")
    monkeypatch.setenv("AGENT_NEON_RESPONSE_TIMEOUT_SECONDS", "invalid")
    assert streamlit_app._agent_stream_read_timeout_seconds("gemini-4-argon") == 1260
    assert streamlit_app._agent_stream_read_timeout_seconds("gemini-4-neon") == 1260


def test_start_new_conversation_creates_thread_and_keeps_prior_messages():
    old_thread_id = "old-thread"
    messages = [{"role": "user", "content": "previous prompt"}]
    streamlit_app.st = SimpleNamespace(
        session_state=SimpleNamespace(
            messages=messages,
            thread_id=old_thread_id,
            last_message_time=123.0,
            inactivity_dismissed=False,
        )
    )

    streamlit_app._start_new_conversation()

    assert streamlit_app.st.session_state.thread_id != old_thread_id
    assert messages == [
        {"role": "user", "content": "previous prompt"},
        {"role": "divider"},
    ]
    assert streamlit_app.st.session_state.last_message_time is None
    assert streamlit_app.st.session_state.inactivity_dismissed is True


def test_start_new_conversation_does_not_duplicate_divider():
    messages = [{"role": "divider"}]
    streamlit_app.st = SimpleNamespace(
        session_state=SimpleNamespace(
            messages=messages,
            thread_id="old-thread",
            last_message_time=None,
            inactivity_dismissed=True,
        )
    )

    streamlit_app._start_new_conversation()

    assert messages == [{"role": "divider"}]
