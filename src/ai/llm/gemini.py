# ============================================================
# src/ai/llm/gemini.py
# LLM Client - Supports Gemini and Ollama
# ============================================================

from langchain_core.language_models.chat_models import BaseChatModel

from src.core.config import get_settings

settings = get_settings()

# Cached instance
_chat_model: BaseChatModel | None = None


def _create_gemini_model(json_mode: bool = False) -> BaseChatModel:
    """Create Gemini model."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        api_key=settings.GEMINI_API_KEY,
        model=settings.GEMINI_CHAT_MODEL,
        temperature=0 if json_mode else 0.1,
        max_retries=3,
    )


def _create_ollama_model(json_mode: bool = False) -> BaseChatModel:
    """Create Ollama model."""
    from langchain_ollama import ChatOllama
    return ChatOllama(
        base_url=settings.OLLAMA_BASE_URL,
        model=settings.OLLAMA_CHAT_MODEL,
        temperature=0 if json_mode else 0.1,
        format="json" if json_mode else None,
    )


class GeminiChat:
    """Wrapper for chat model with common configurations."""

    def __init__(self, json_mode: bool = False):
        self.llm = get_chat_model(json_mode=json_mode)

    async def invoke(self, messages: list) -> str:
        """Invoke LLM with messages."""
        response = await self.llm.ainvoke(messages)
        return response.content

    def invoke_sync(self, messages: list) -> str:
        """Synchronous invoke."""
        response = self.llm.invoke(messages)
        return response.content


def get_chat_model(json_mode: bool = False) -> BaseChatModel:
    """
    Get chat model instance based on LLM_PROVIDER setting.
    
    Args:
        json_mode: If True, configure for JSON output
    
    Returns:
        BaseChatModel instance (Gemini or Ollama)
    """
    global _chat_model

    provider = settings.LLM_PROVIDER.lower()
    
    if json_mode:
        # Always create new for JSON mode
        if provider == "ollama":
            return _create_ollama_model(json_mode=True)
        return _create_gemini_model(json_mode=True)

    if _chat_model is None:
        if provider == "ollama":
            _chat_model = _create_ollama_model()
        else:
            _chat_model = _create_gemini_model()

    return _chat_model


async def check_llm_health() -> bool:
    """Check if LLM is accessible."""
    try:
        model = get_chat_model()
        response = await model.ainvoke([{"role": "user", "content": "Hi"}])
        return bool(response.content)
    except Exception:
        return False


# Alias for backward compatibility
check_gemini_health = check_llm_health
