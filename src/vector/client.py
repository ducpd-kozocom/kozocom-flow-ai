# ============================================================
# src/vector/client.py
# Pinecone Vector Store Client
# ============================================================

from typing import Any

from src.core.config import get_settings

settings = get_settings()


def is_pinecone_enabled() -> bool:
    """Check if Pinecone is enabled."""
    return settings.is_pinecone_enabled


class PineconeClient:
    """Pinecone client wrapper."""

    def __init__(self):
        self._client = None
        self._index = None

    def _get_client(self):
        """Lazy load Pinecone client."""
        if not is_pinecone_enabled():
            return None

        if self._client is None:
            try:
                from pinecone import Pinecone
                self._client = Pinecone(api_key=settings.PINECONE_API_KEY)
            except Exception:
                return None

        return self._client

    def _get_index(self):
        """Get or create Pinecone index."""
        if self._index is not None:
            return self._index

        client = self._get_client()
        if client is None:
            return None

        try:
            index_name = settings.PINECONE_INDEX_NAME
            existing = [idx.name for idx in client.list_indexes()]

            if index_name not in existing:
                from pinecone import ServerlessSpec
                client.create_index(
                    name=index_name,
                    dimension=4096,
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1")
                )

            self._index = client.Index(index_name)
        except Exception:
            return None

        return self._index

    def upsert(self, vectors: list[dict[str, Any]]) -> bool:
        """Upsert vectors to index."""
        index = self._get_index()
        if index is None:
            return False

        try:
            index.upsert(vectors=vectors)
            return True
        except Exception:
            return False

    def query(
        self,
        vector: list[float],
        top_k: int = 5,
        include_metadata: bool = True
    ) -> list[dict[str, Any]]:
        """Query similar vectors."""
        index = self._get_index()
        if index is None:
            return []

        try:
            results = index.query(
                vector=vector,
                top_k=top_k,
                include_metadata=include_metadata
            )
            return [
                {
                    "id": m.id,
                    "score": m.score,
                    "metadata": m.metadata or {}
                }
                for m in results.matches
            ]
        except Exception:
            return []

    def delete(self, ids: list[str]) -> bool:
        """Delete vectors by ID."""
        index = self._get_index()
        if index is None:
            return False

        try:
            index.delete(ids=ids)
            return True
        except Exception:
            return False
