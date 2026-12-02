"""Retry transient Google failures before a Gemini stream delivers a chunk."""

import asyncio
import random
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

from google.genai.errors import APIError
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.load.serializable import (
    SerializedConstructor,
    SerializedNotImplemented,
)
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_google_genai import ChatGoogleGenerativeAI
from langfuse import get_client

from psap_agent.utils.pylogger import get_python_logger

_MAX_ATTEMPTS = 3
_RETRYABLE_STATUS_CODES = frozenset({502, 503, 504})
logger = get_python_logger()


class GeminiModelUnavailableError(RuntimeError):
    """A temporary Gemini failure that the current model step could not recover from."""

    def __init__(
        self,
        *,
        model: str,
        status_code: int,
        attempts: int,
        partial_output: bool,
    ) -> None:
        super().__init__("Gemini is temporarily unavailable. Please try again.")
        self.model = model
        self.status_code = status_code
        self.attempts = attempts
        self.partial_output = partial_output

    def as_event_content(self) -> dict[str, Any]:
        return {
            "message": str(self),
            "recoverable": True,
            "error_type": "model_unavailable",
            "provider": "gemini",
            "model": self.model,
            "status_code": self.status_code,
            "attempts": self.attempts,
            "partial_output": self.partial_output,
        }


def _record_retry_attempt(model: str, attempt: int, outcome: dict[str, Any]) -> None:
    status = outcome["status"]
    level = {"retrying": "WARNING", "failed": "ERROR"}.get(status, "DEFAULT")
    try:
        client = get_client()
        if client.get_current_observation_id() is not None:
            client.create_event(
                name="gemini-stream-attempt",
                metadata={
                    "model": model,
                    "attempt": attempt,
                    "max_attempts": _MAX_ATTEMPTS,
                },
                output=outcome,
                level=level,
                status_message=status,
            )
    except Exception:
        logger.warning("Could not record Gemini attempt outcome", exc_info=True)


class RetryingGeminiChatModel(ChatGoogleGenerativeAI):
    """Retry one model stream within its caller's existing deadline."""

    name: str | None = ChatGoogleGenerativeAI.__name__

    def to_json(self) -> SerializedConstructor | SerializedNotImplemented:
        serialized = super().to_json()
        # Langfuse falls back to the serialized class ID when there is no name.
        serialized["name"] = self.get_name()
        return serialized

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        # The pinned SDK drops request retry options when opening a stream.
        # Keep retries at this boundary even when the SDK starts honoring them.
        kwargs["max_retries"] = 1
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            sent_chunk = False
            outcome: dict[str, Any] = {"status": "interrupted"}
            try:
                async with aclosing(
                    super()._astream(
                        messages, stop=stop, run_manager=run_manager, **kwargs
                    )
                ) as stream:
                    async for chunk in stream:
                        sent_chunk = True
                        yield chunk
                outcome = {"status": "success"}
                return
            except APIError as error:
                retry = (
                    error.code in _RETRYABLE_STATUS_CODES
                    and not sent_chunk
                    and attempt < _MAX_ATTEMPTS
                )
                outcome = {
                    "status": "retrying" if retry else "failed",
                    "status_code": error.code,
                    "partial_output": sent_chunk,
                }
                if not retry:
                    if error.code in _RETRYABLE_STATUS_CODES:
                        raise GeminiModelUnavailableError(
                            model=self.model,
                            status_code=error.code,
                            attempts=attempt,
                            partial_output=sent_chunk,
                        ) from error
                    raise
            except Exception:
                outcome = {"status": "failed", "partial_output": sent_chunk}
                raise
            finally:
                if attempt > 1 or outcome.get("status_code") in _RETRYABLE_STATUS_CODES:
                    _record_retry_attempt(self.model, attempt, outcome)

            delay = 2 ** (attempt - 1) + random.uniform(0, 0.5)
            logger.info(
                f"Retrying Gemini stream after HTTP {outcome['status_code']} "
                f"(attempt {attempt}/{_MAX_ATTEMPTS}, backoff {delay:.2f}s)"
            )
            await asyncio.sleep(delay)
