# ============================================================
# src/ai/embeddings/ollama.py
# Ollama Embeddings Client
# ============================================================

from langchain_ollama import OllamaEmbeddings

from src.core.config import get_settings

settings = get_settings()

# Cached instance
_embeddings: OllamaEmbeddings | None = None


class OllamaEmbedder:
    """Wrapper for OllamaEmbeddings."""

    def __init__(self):
        self.embeddings = OllamaEmbeddings(
            base_url=settings.OLLAMA_BASE_URL,
            model=settings.OLLAMA_EMBED_MODEL,
        )

    async def embed_text(self, text: str) -> list[float]:
        """Create embedding for single text."""
        return await self.embeddings.aembed_query(text)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Create embeddings for multiple texts."""
        return await self.embeddings.aembed_documents(texts)

    def embed_text_sync(self, text: str) -> list[float]:
        """Synchronous embedding."""
        return self.embeddings.embed_query(text)


def get_embeddings() -> OllamaEmbeddings:
    """Get OllamaEmbeddings instance."""
    global _embeddings

    if _embeddings is None:
        _embeddings = OllamaEmbeddings(
            base_url=settings.OLLAMA_BASE_URL,
            model=settings.OLLAMA_EMBED_MODEL,
        )

    return _embeddings
