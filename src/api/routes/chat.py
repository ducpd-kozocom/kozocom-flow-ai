# ============================================================
# src/api/routes/chat.py
# Smart Chat Endpoints with LangGraph Agent
# ============================================================

from typing import Any
import logging

logger = logging.getLogger(__name__)

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.api.deps import CandidateRepo, JobRepo, VectorServiceDep
from src.ai.chat import run_chat  # LangGraph-based chat agent


router = APIRouter(prefix="/chat", tags=["Smart Chat"])


# ─────────────────────────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────────────────────────
class ChatQueryRequest(BaseModel):
    """Request for smart chat query."""
    message: str = Field(..., min_length=1, description="User message")
    conversation_id: str | None = Field(None, description="Optional conversation ID")


class ChatQueryResponse(BaseModel):
    """Response from smart chat."""
    message: str
    data: dict[str, Any] | None = None
    sources: list[str] | None = None
    validation: dict[str, Any] | None = None  # Validation info from LangGraph


# ─────────────────────────────────────────────────────────────
# LANGGRAPH CHAT ENDPOINT (New - with validation & retry)
# ─────────────────────────────────────────────────────────────
@router.post("/query", response_model=ChatQueryResponse)
async def chat_query(
    request: ChatQueryRequest,
    candidate_repo: CandidateRepo,
    job_repo: JobRepo,
    vector_service: VectorServiceDep,
):
    """
    Smart chat endpoint using LangGraph agent with validation & self-correction.
    
    Features:
    - LLM-driven tool selection (not rule-based)
    - Answer validation against retrieved data
    - Automatic retry if answer is incorrect
    - Hallucination detection
    
    Examples:
    - "How many candidates do we have?"
    - "Find candidates with Python experience"
    - "Tell me about Dev Pham"
    - "What's the average years of experience?"
    """
    try:
        result = await run_chat(
            message=request.message,
            candidate_repo=candidate_repo,
            job_repo=job_repo,
            vector_service=vector_service,
            conversation_id=request.conversation_id,
            max_retries=2,
        )
        
        # Check if result contains an error (e.g., rate limit)
        if result.get("error"):
            error_msg = result["error"]
            if "RESOURCE_EXHAUSTED" in error_msg or "429" in error_msg:
                raise HTTPException(429, "API rate limit exceeded. Please try again later.")
        
        return ChatQueryResponse(
            message=result["message"],
            data=result.get("data"),
            sources=result.get("sources"),
            validation=result.get("validation"),
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat query failed: {e}", exc_info=True)
        error_str = str(e)
        if "RESOURCE_EXHAUSTED" in error_str or "429" in error_str:
            raise HTTPException(429, "API rate limit exceeded. Please try again later.")
        raise HTTPException(500, f"Chat query failed: {error_str}")
