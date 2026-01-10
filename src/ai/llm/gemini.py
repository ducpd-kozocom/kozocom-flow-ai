# ============================================================
# src/ai/llm/gemini.py
# Gemini LLM Client
# ============================================================

from langchain_google_genai import ChatGoogleGenerativeAI

from src.core.config import get_settings

settings = get_settings()

# Cached instance
_chat_model: ChatGoogleGenerativeAI | None = None


class GeminiChat:
    """Wrapper for ChatGoogleGenerativeAI with common configurations."""

    def __init__(self, json_mode: bool = False):
        self.llm = ChatGoogleGenerativeAI(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_CHAT_MODEL,
            temperature=0 if json_mode else 0.1,
        )

    async def invoke(self, messages: list) -> str:
        """Invoke LLM with messages."""
        response = await self.llm.ainvoke(messages)
        return response.content

    def invoke_sync(self, messages: list) -> str:
        """Synchronous invoke."""
        response = self.llm.invoke(messages)
        return response.content


def get_chat_model(json_mode: bool = False) -> ChatGoogleGenerativeAI:
    """
    Get ChatGoogleGenerativeAI instance.
    
    Args:
        json_mode: If True, configure for JSON output
    
    Returns:
        ChatGoogleGenerativeAI instance
    """
    global _chat_model

    if json_mode:
        # Always create new for JSON mode
        return ChatGoogleGenerativeAI(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_CHAT_MODEL,
            temperature=0,
        )

    if _chat_model is None:
        _chat_model = ChatGoogleGenerativeAI(
            api_key=settings.GEMINI_API_KEY,
            model=settings.GEMINI_CHAT_MODEL,
            temperature=0.1,
        )

    return _chat_model


async def check_gemini_health() -> bool:
    """Check if Gemini is accessible."""
    try:
        model = get_chat_model()
        # Simple test
        response = await model.ainvoke([{"role": "user", "content": "Hello"}])
        return bool(response.content)
    except Exception:
        return False
