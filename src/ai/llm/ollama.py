# ============================================================
# src/ai/llm/ollama.py
# Ollama LLM Client
# ============================================================

from langchain_ollama import ChatOllama

from src.core.config import get_settings

settings = get_settings()

# Cached instance
_chat_model: ChatOllama | None = None


class OllamaChat:
    """Wrapper for ChatOllama with common configurations."""

    def __init__(self, json_mode: bool = False):
        self.llm = ChatOllama(
            base_url=settings.OLLAMA_BASE_URL,
            model=settings.OLLAMA_REASONING_MODEL,
            temperature=0 if json_mode else 0.1,
            format="json" if json_mode else "",
        )

    async def invoke(self, messages: list) -> str:
        """Invoke LLM with messages."""
        response = await self.llm.ainvoke(messages)
        return response.content

    def invoke_sync(self, messages: list) -> str:
        """Synchronous invoke."""
        response = self.llm.invoke(messages)
        return response.content


def get_chat_model(json_mode: bool = False) -> ChatOllama:
    """
    Get ChatOllama instance.
    
    Args:
        json_mode: If True, configure for JSON output
    
    Returns:
        ChatOllama instance
    """
    global _chat_model

    if json_mode:
        # Always create new for JSON mode
        return ChatOllama(
            base_url=settings.OLLAMA_BASE_URL,
            model=settings.OLLAMA_CHAT_MODEL,
            temperature=0,
            format="json",
        )

    if _chat_model is None:
        _chat_model = ChatOllama(
            base_url=settings.OLLAMA_BASE_URL,
            model=settings.OLLAMA_CHAT_MODEL,
            temperature=0.1,
        )

    return _chat_model


async def check_ollama_health() -> bool:
    """Check if Ollama is accessible."""
    import httpx

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{settings.OLLAMA_BASE_URL}/api/tags",
                timeout=5.0
            )
            return response.status_code == 200
    except Exception:
        return False
