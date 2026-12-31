"""Schema definitions for the PSAP agent.

This module contains Pydantic models and TypedDict definitions for
request/response validation, data serialization, and API documentation
for the PSAP agent service.
"""

from typing import Any, Literal, NotRequired, Self

from pydantic import BaseModel, Field, model_validator
from typing_extensions import TypedDict

from psap_agent.src.settings import settings

GeminiThinkingLevel = Literal["low", "medium", "high"]


class UserInput(BaseModel):
    """Basic user input model for agent interactions.

    This model represents the core user input structure used across
    different endpoints in the PSAP agent API.
    """

    message: str = Field(
        description="User input message to be processed by the agent.",
        examples=["What is 2 multiplied by 3?"],
    )
    thread_id: str | None = Field(
        description="Thread ID to persist and continue a multi-turn conversation. Auto-generated if not provided.",
        default=None,
        examples=["847c6285-8fc9-4560-a83f-4e6285809254"],
    )
    session_id: str | None = Field(
        description="Session ID to persist and continue a conversation across multiple threads.",
        default=None,
        examples=["847c6285-8fc9-4560-a83f-4e6285809254"],
    )
    user_id: str | None = Field(
        description="User ID to persist and continue a conversation across multiple threads.",
        default=None,
        examples=["847c6285-8fc9-4560-a83f-4e6285809254"],
    )


class StreamRequest(UserInput):
    """User input model for streaming agent responses.

    Extends UserInput with streaming-specific configuration options
    for real-time response generation.
    """

    stream_tokens: bool = Field(
        description="Whether to stream LLM tokens to the client in real-time.",
        default=True,
    )
    forge_final_turn: bool = Field(
        description="Marks the final turn of a Forge analysis thread for checkpoint retention.",
        default=False,
    )
    model: str | None = Field(
        description="Optional model override. Supports Gemini, OpenAI, and Claude (via Vertex AI) models. When not provided, the server default is used.",
        default=None,
        examples=[
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-3.8-flash",
            "gemini-4-argon",
            "openai:<model-id>",
            "gemini-3.1-pro-preview",
            "claude-opus-4-6",
            "claude-sonnet-4-6",
        ],
    )
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh", "max"] | None = Field(
        description="Optional OpenAI reasoning effort. Applies only to OpenAI models; xhigh is the API value for extra-high thinking.",
        default=None,
        examples=["medium", "xhigh"],
    )
    thinking_level: GeminiThinkingLevel | None = Field(
        description="Optional thinking level for Gemini 4 Argon and Neon.",
        default=None,
        examples=["medium", "high"],
    )

    @model_validator(mode="after")
    def validate_thinking_level_model(self) -> Self:
        if self.thinking_level is not None:
            model = (self.model or settings.GEMINI_MODEL).strip().lower().removeprefix("models/")
            if model not in {"gemini-4-argon", "gemini-4-neon"}:
                raise ValueError("thinking_level is available for Gemini 4 Argon and Neon")
        return self


class ToolCall(TypedDict):
    """Represents a request to call a tool.

    This TypedDict defines the structure for tool call requests,
    including the tool name, arguments, and optional identifier.
    """

    name: str
    """The name of the tool to be called."""
    args: dict[str, Any]
    """The arguments to pass to the tool call."""
    id: str | None
    """An optional identifier associated with the tool call."""
    type: NotRequired[Literal["tool_call"]]
    """The type identifier for tool calls."""


class ChatMessage(BaseModel):
    """Message model for chat conversations.

    This model represents individual messages in a chat conversation,
    supporting different message types and metadata.
    """

    type: Literal["human", "ai", "tool", "custom"] = Field(
        description="The role or type of the message in the conversation.",
        examples=["human", "ai", "tool", "custom"],
    )
    content: str = Field(
        description="The text content of the message.",
        examples=["Hello, world!"],
    )
    tool_calls: list[ToolCall] = Field(
        description="Tool calls included in this message.",
        default=[],
    )
    tool_call_id: str | None = Field(
        description="ID of the tool call that this message is responding to.",
        default=None,
        examples=["call_Jja7J89XsjrOLA5r!MEOW!SL"],
    )
    run_id: str | None = Field(
        description="Run ID associated with this message for tracking.",
        default=None,
        examples=["847c6285-8fc9-4560-a83f-4e6285809254"],
    )
    langfuse_trace_id: str | None = Field(
        description="Langfuse trace ID associated with this message.",
        default=None,
        examples=["0123456789abcdef0123456789abcdef"],
    )
    thread_id: str | None = Field(
        description="Thread ID associated with this message for conversation tracking.",
        default=None,
        examples=["847c6285-8fc9-4560-a83f-4e6285809254"],
    )
    session_id: str | None = Field(
        description="Session ID associated with this message for session tracking.",
        default=None,
        examples=["847c6285-8fc9-4560-a83f-4e6285809254"],
    )
    ai_call_id: str | None = Field(
        description="Unique identifier for the AI call that generated this message.",
        default=None,
        examples=["ai_call_847c6285-8fc9-4560-a83f-4e6285809254"],
    )
    response_metadata: dict[str, Any] = Field(
        description="Additional metadata for the response, such as headers, logprobs, or token counts.",
        default={},
    )
    custom_data: dict[str, Any] = Field(
        description="Custom data associated with this message.",
        default={},
    )


class FeedbackRequest(BaseModel):
    """Feedback model for recording user feedback to LangFuse.

    This model represents feedback data that can be recorded to
    LangFuse for analytics and monitoring purposes.
    """

    run_id: str = Field(
        description="Run ID to record feedback for.",
        examples=["847c6285-8fc9-4560-a83f-4e6285809254"],
    )
    langfuse_trace_id: str | None = Field(
        description="Explicit Langfuse trace ID. Preferred over run-ID lookup.",
        default=None,
        examples=["0123456789abcdef0123456789abcdef"],
    )
    key: str = Field(
        description="Feedback key identifier.",
        examples=["human-feedback-stars"],
    )
    score: float = Field(
        description="Feedback score value.",
        examples=[0.8],
    )
    kwargs: dict[str, Any] = Field(
        description="Additional feedback parameters passed to LangFuse.",
        default={},
        examples=[{"comment": "In-line human feedback"}],
    )


class FeedbackResponse(BaseModel):
    """Response model for feedback operations.

    Simple response model indicating successful feedback recording.
    """

    status: Literal["success"] = "success"


class ChatHistoryResponse(BaseModel):
    """Response model for chat history requests.

    Contains a list of chat messages representing the conversation history.
    """

    messages: list[ChatMessage]
