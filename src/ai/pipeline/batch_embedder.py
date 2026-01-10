# ============================================================
# src/ai/pipeline/batch_embedder.py
# Async Batch Embedding with Concurrency Control
# ============================================================

import asyncio
import hashlib
from typing import Any, Protocol


class EmbedderProtocol(Protocol):
    """Protocol for embedder implementations."""
    async def embed_text(self, text: str) -> list[float]: ...


class BatchEmbedder:
    """Async batch embedding with concurrency control and caching."""
    
    def __init__(self, embedder: EmbedderProtocol, max_concurrent: int = 3):
        self.embedder = embedder
        self.sem = asyncio.Semaphore(max_concurrent)
        self._cache: dict[str, list[float]] = {}
    
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts with deduplication and caching."""
        # Deduplicate while preserving order
        seen: dict[str, int] = {}
        unique_texts: list[str] = []
        for text in texts:
            if text not in seen:
                seen[text] = len(unique_texts)
                unique_texts.append(text)
        
        # Embed unique texts in parallel
        tasks = [self._embed_one(t) for t in unique_texts]
        results = await asyncio.gather(*tasks)
        
        # Map back to original order
        text_to_embedding = dict(zip(unique_texts, results))
        return [text_to_embedding[t] for t in texts]
    
    async def embed_one(self, text: str) -> list[float]:
        """Embed single text with caching."""
        return await self._embed_one(text)
    
    async def _embed_one(self, text: str) -> list[float]:
        """Internal embed with semaphore and cache."""
        text_hash = self._hash(text)
        
        # Check cache
        if text_hash in self._cache:
            return self._cache[text_hash]
        
        # Embed with concurrency limit
        async with self.sem:
            embedding = await self.embedder.embed_text(text)
            self._cache[text_hash] = embedding
            return embedding
    
    def _hash(self, text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()
    
    def clear_cache(self):
        """Clear the embedding cache."""
        self._cache.clear()
