"""Exercise recovery at the Gemini stream boundary and within the agent graph."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from google.genai.errors import ServerError
from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

from psap_agent.src.core import gemini_stream_retry
from psap_agent.src.core.agent import _budgeted_model_and_prompt
from psap_agent.src.core.context_budget import bound_model_context
from psap_agent.src.core.gemini_stream_retry import GeminiModelUnavailableError
from psap_agent.src.core.model_factory import create_chat_model


def _server_error(code=503):
    return ServerError(code, {"error": {"code": code, "message": "Synthetic outage"}})


@pytest.fixture
def gemini_model(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "gemini-retry-test-key")
    return create_chat_model("gemini-4-argon")


@pytest.fixture
def backoff_sleep(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(gemini_stream_retry, "asyncio", SimpleNamespace(sleep=sleep))
    return sleep


@pytest.mark.asyncio
async def test_stream_recovers_after_tool_call_without_replaying_tool(
    monkeypatch, gemini_model, backoff_sleep
):
    tool_execution = Mock()
    had_tool_evidence = []
    observations = [Mock(), Mock(), Mock()]
    langfuse = Mock()
    langfuse.get_current_observation_id.return_value = "active-observation"
    langfuse.start_observation.side_effect = observations
    monkeypatch.setattr(gemini_stream_retry, "get_client", lambda: langfuse)

    @tool
    def record_evidence() -> str:
        """Get the evidence for the report."""
        tool_execution()
        return "sample evidence"

    async def provider_stream(_self, messages, **kwargs):
        assert kwargs["max_retries"] == 1
        had_tool_evidence.append(any(isinstance(msg, ToolMessage) for msg in messages))
        if len(had_tool_evidence) == 1:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": "record_evidence",
                            "args": "{}",
                            "id": "call-1",
                            "index": 0,
                        }
                    ],
                )
            )
        elif len(had_tool_evidence) == 2:
            raise _server_error()
        else:
            yield ChatGenerationChunk(message=AIMessageChunk(content="Evidence found."))

    monkeypatch.setattr(ChatGoogleGenerativeAI, "_astream", provider_stream)
    model, prompt = _budgeted_model_and_prompt(
        gemini_model, [record_evidence], "System rules"
    )
    graph = create_react_agent(
        model=model,
        tools=[record_evidence],
        prompt=prompt,
        pre_model_hook=bound_model_context,
    )

    updates = [
        value
        async for mode, value in graph.astream(
            {"messages": [HumanMessage(content="Investigate")]},
            stream_mode=["updates", "messages"],
        )
        if mode == "updates"
    ]

    assert updates[-1]["agent"]["messages"][-1].content == "Evidence found."
    assert had_tool_evidence == [False, True, True]
    tool_execution.assert_called_once_with()
    backoff_sleep.assert_awaited_once()
    assert [
        call.kwargs["metadata"]["attempt"]
        for call in langfuse.start_observation.call_args_list
    ] == [1, 1, 2]
    assert [span.update.call_args.kwargs["level"] for span in observations] == [
        "DEFAULT",
        "WARNING",
        "DEFAULT",
    ]
    for span in observations:
        span.end.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [502, 503, 504])
async def test_persistent_gateway_error_is_limited_to_three_requests(
    monkeypatch, gemini_model, backoff_sleep, code
):
    request_once = AsyncMock(side_effect=_server_error(code))
    monkeypatch.setattr(
        gemini_model.client._api_client, "_async_request_once", request_once
    )

    with pytest.raises(GeminiModelUnavailableError) as failure:
        async for _ in gemini_model.astream("Investigate"):
            pytest.fail("The failed model unexpectedly produced output")

    assert request_once.await_count == 3
    assert backoff_sleep.await_count == 2
    assert failure.value.status_code == code
    assert failure.value.attempts == 3
    assert not failure.value.partial_output


@pytest.mark.asyncio
async def test_partial_model_output_is_not_replayed(
    monkeypatch, gemini_model, backoff_sleep
):
    async def provider_stream(_self, _messages, **_kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content="Partial response"))
        raise _server_error()

    monkeypatch.setattr(ChatGoogleGenerativeAI, "_astream", provider_stream)
    chunks = []
    with pytest.raises(GeminiModelUnavailableError) as failure:
        async for chunk in gemini_model.astream("Investigate"):
            chunks.append(chunk.content)

    assert chunks == ["Partial response"]
    assert failure.value.attempts == 1
    assert failure.value.partial_output
    backoff_sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_other_statuses_keep_their_original_exception(
    monkeypatch, gemini_model, backoff_sleep
):
    error = _server_error(500)
    request_once = AsyncMock(side_effect=error)
    monkeypatch.setattr(
        gemini_model.client._api_client, "_async_request_once", request_once
    )

    with pytest.raises(ServerError) as failure:
        async for _ in gemini_model.astream("Investigate"):
            pytest.fail("The failed model unexpectedly produced output")

    assert failure.value is error
    request_once.assert_awaited_once()
    backoff_sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancellation_during_backoff_prevents_next_attempt(
    monkeypatch, gemini_model, backoff_sleep
):
    request_once = AsyncMock(side_effect=_server_error())
    monkeypatch.setattr(
        gemini_model.client._api_client, "_async_request_once", request_once
    )
    backoff_sleep.side_effect = asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        async for _ in gemini_model.astream("Investigate"):
            pytest.fail("The failed model unexpectedly produced output")

    request_once.assert_awaited_once()
