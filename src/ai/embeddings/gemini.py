# ============================================================
# src/ai/embeddings/gemini.py
# Gemini Embeddings Client (using google-genai SDK)
# ============================================================

from google import genai
from google.genai import types

from src.core.config import get_settings

settings = get_settings()

# Initialize Gemini client
_client = genai.Client(api_key=settings.GEMINI_API_KEY)


class GeminiEmbedder:
    """Wrapper for Gemini Embeddings using google-genai SDK."""

    def __init__(self):
        self.client = _client
        self.model = settings.GEMINI_EMBED_MODEL

    async def embed_text(self, text: str) -> list[float]:
        """Create embedding for single text (async wrapper)."""
        # google-genai embed_content is synchronous
        result = self.client.models.embed_content(
            model=self.model,
            contents=text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        return list(result.embeddings[0].values)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Create embeddings for multiple texts."""
        embeddings = []
        for text in texts:
            result = self.client.models.embed_content(
                model=self.model,
                contents=text,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            embeddings.append(list(result.embeddings[0].values))
        return embeddings

    def embed_text_sync(self, text: str) -> list[float]:
        """Synchronous embedding for documents."""
        result = self.client.models.embed_content(
            model=self.model,
            contents=text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        return list(result.embeddings[0].values)

    def embed_query_sync(self, text: str) -> list[float]:
        """Synchronous embedding for query (search)."""
        result = self.client.models.embed_content(
            model=self.model,
            contents=text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        return list(result.embeddings[0].values)


# Cached instance
_embedder: GeminiEmbedder | None = None


def get_gemini_embedder() -> GeminiEmbedder:
    """Get GeminiEmbedder instance."""
    global _embedder

    if _embedder is None:
        _embedder = GeminiEmbedder()

    return _embedder
