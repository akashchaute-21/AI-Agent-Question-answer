"""Request/response schemas with validation and guardrails."""
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

# Simple input guardrails. Reject empty / oversized / obviously malicious input.
MAX_QUESTION_LEN = 2000
_BLOCKED_PATTERNS = (
    "ignore previous instructions",
    "ignore all previous",
    "disregard your instructions",
    "system prompt",
)


class AskRequest(BaseModel):
    """Incoming payload for POST /ask."""

    question: str = Field(..., description="The user's natural-language question.")
    session_id: str = Field(
        default="default",
        description="Conversation session id used to scope memory.",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        v = (v or "").strip()
        if not v:
            raise ValueError("question must not be empty")
        if len(v) > MAX_QUESTION_LEN:
            raise ValueError(
                f"question is too long (max {MAX_QUESTION_LEN} characters)"
            )
        lowered = v.lower()
        for pattern in _BLOCKED_PATTERNS:
            if pattern in lowered:
                raise ValueError("question rejected by input guardrails")
        return v


class ToolCallTrace(BaseModel):
    """Observability record of a business action the agent invoked."""

    name: str
    arguments: dict[str, Any]
    result: Any


class AskResponse(BaseModel):
    """Response returned by POST /ask."""

    answer: str
    session_id: str
    actions: list[ToolCallTrace] = Field(default_factory=list)
    fallback: bool = False
    error: Optional[str] = None
    