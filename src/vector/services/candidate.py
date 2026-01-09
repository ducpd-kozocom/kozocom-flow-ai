# ============================================================
# src/vector/services/candidate.py
# Candidate Vector Operations
# ============================================================

from typing import Any

from src.ai.embeddings import OllamaEmbedder
from src.vector.client import PineconeClient, is_pinecone_enabled


class CandidateVectorService:
    """Service for candidate vector operations."""

    def __init__(self):
        self.embedder = OllamaEmbedder()
        self.pinecone = PineconeClient()

    async def embed_candidate(
        self,
        candidate_id: int,
        text: str,
        metadata: dict[str, Any] | None = None
    ) -> str | None:
        """
        Create and store candidate embedding.
        
        Returns:
            Vector ID if successful, None otherwise
        """
        if not is_pinecone_enabled():
            return None

        vector_id = f"candidate_{candidate_id}"

        try:
            embedding = await self.embedder.embed_text(text)

            meta = metadata or {}
            meta["candidate_id"] = candidate_id
            meta["text_preview"] = text[:500]

            success = self.pinecone.upsert([{
                "id": vector_id,
                "values": embedding,
                "metadata": meta
            }])

            if success:
                return vector_id

        except Exception:
            pass

        return None

    async def search_similar(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict[str, Any]]:
        """
        Search similar candidates.
        
        Returns:
            List of {candidate_id, score, metadata}
        """
        if not is_pinecone_enabled():
            return []

        try:
            query_vector = await self.embedder.embed_text(query)

            results = self.pinecone.query(
                vector=query_vector,
                top_k=top_k
            )

            return [
                {
                    "candidate_id": r["metadata"].get("candidate_id"),
                    "score": r["score"],
                    "metadata": r["metadata"]
                }
                for r in results
            ]

        except Exception:
            return []

    async def delete_candidate(self, candidate_id: int) -> bool:
        """Delete candidate vector."""
        if not is_pinecone_enabled():
            return True

        vector_id = f"candidate_{candidate_id}"
        return self.pinecone.delete([vector_id])
