# src/ai/chat/state.py
"""Chat Agent State for LangGraph."""

from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict
import operator


@dataclass(slots=True)
class ToolResult:
    """Result from executing a tool."""
    tool: str
    data: dict[str, Any] | None = None
    error: str | None = None


@dataclass(slots=True)
class Validation:
    """Answer validation result."""
    valid: bool
    action: Literal["accept", "retry_tools", "retry_answer"] = "accept"
    reason: str = ""


class ChatState(TypedDict, total=False):
    """State for chat agent workflow."""
    # Input
    query: str
    # Tool execution  
    tool_calls: Annotated[list[dict], operator.add]
    tool_results: Annotated[list[ToolResult], operator.add]
    # Answer
    answer: str | None
    confidence: float
    sources: list[str]
    # Validation & retry
    validation: Validation | None
    retries: int
    max_retries: int
    # Output
    done: bool

