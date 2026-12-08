"""Agent response timeout policy for model-specific execution limits."""


def get_agent_response_timeout_seconds(
    model_name: str | None,
    default_timeout_seconds: int,
    argon_timeout_seconds: int,
    neon_timeout_seconds: int,
) -> int:
    """Apply the model-specific minimum without shortening the general timeout."""
    model_id = (model_name or "").strip().lower().removeprefix("models/")
    if model_id.startswith("gemini-4-argon"):
        return max(default_timeout_seconds, argon_timeout_seconds)
    if model_id.startswith("gemini-4-neon"):
        return max(default_timeout_seconds, neon_timeout_seconds)
    return default_timeout_seconds
