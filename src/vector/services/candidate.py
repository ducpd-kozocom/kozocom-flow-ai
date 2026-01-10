# ============================================================
# src/vector/services/candidate.py
# Candidate Vector Operations
# ============================================================

import logging
from typing import Any

from src.ai.embeddings import GeminiEmbedder
from src.vector.client import PineconeClient, is_pinecone_enabled

logger = logging.getLogger(__name__)


class CandidateVectorService:
    """Service for candidate vector operations."""

    def __init__(self):
        self.embedder = GeminiEmbedder()
        self.pinecone = PineconeClient()

    async def embed_candidate(
        self,
        candidate_id: int,
        text: str,
        metadata: dict[str, Any] | None = None
    ) -> str | None:
        """Create and store candidate embedding."""
        if not is_pinecone_enabled():
            return None

        vector_id = f"candidate_{candidate_id}"

        try:
            embedding = await self.embedder.embed_text(text)

            meta = metadata or {}
            meta["candidate_id"] = candidate_id
            meta["text_preview"] = text[:500]

            if self.pinecone.upsert([{
                "id": vector_id,
                "values": embedding,
                "metadata": meta
            }]):
                return vector_id
        except Exception as e:
            logger.error(f"Error embedding candidate {candidate_id}: {e}")

        return None

    async def search_similar(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Search similar candidates."""
        if not is_pinecone_enabled():
            return []

        try:
            query_vector = await self.embedder.embed_text(query)
            results = self.pinecone.query(vector=query_vector, top_k=top_k)
            
            return [
                {
                    "candidate_id": r["metadata"].get("candidate_id"),
                    "score": r["score"],
                    "metadata": r["metadata"]
                }
                for r in results
            ]
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

    async def delete_candidate(self, candidate_id: int) -> bool:
        """Delete candidate vector."""
        if not is_pinecone_enabled():
            return True
        return self.pinecone.delete([f"candidate_{candidate_id}"])
    
    def get_index_stats(self) -> dict[str, Any]:
        """Get Pinecone index statistics."""
        return self.pinecone.get_stats()
