# ============================================================
# src/ai/pipeline/cv_pipeline.py
# High-Performance CV Processing Pipeline
# ============================================================

import asyncio
import hashlib
import re
from dataclasses import dataclass
from typing import Any
from datetime import datetime


@dataclass
class ProcessingResult:
    """Result of processing a single CV."""
    filename: str
    candidate_id: int
    extracted: dict[str, Any]
    vector_id: str | None
    success: bool
    error: str | None = None


class CVPipeline:
    """High-performance CV processing pipeline with parallel execution."""
    
    def __init__(
        self,
        pdf_extractor,
        llm_extractor,
        embedder,
        session_factory,  # Session factory to create new sessions
        repo_class,       # Repository class to instantiate
        vector_client,
        max_concurrent: int = 5
    ):
        self.pdf = pdf_extractor
        self.llm = llm_extractor
        self.embedder = embedder
        self.session_factory = session_factory
        self.repo_class = repo_class
        self.vector = vector_client
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self._cache: dict[str, ProcessingResult] = {}
    
    async def process_batch(
        self, 
        files: list[tuple[str, bytes]]
    ) -> list[ProcessingResult]:
        """
        Process multiple CVs in parallel with controlled concurrency.
        
        Args:
            files: List of (filename, content_bytes) tuples
            
        Returns:
            List of ProcessingResult for each file
        """
        tasks = [self._process_one(name, content) for name, content in files]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Convert exceptions to ProcessingResult
        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                final_results.append(ProcessingResult(
                    filename=files[i][0],
                    candidate_id=0,
                    extracted={},
                    vector_id=None,
                    success=False,
                    error=str(result)
                ))
            else:
                final_results.append(result)
        
        return final_results
    
    async def _process_one(self, filename: str, content: bytes) -> ProcessingResult:
        """Process single CV with semaphore limit."""
        print(f'[{datetime.now().strftime("%H:%M:%S")}] Before processing {filename}')
        async with self.semaphore:
            try:
                # 1. Parse PDF
                raw_text = self.pdf.extract_text(content)
                if not raw_text or len(raw_text) < 50:
                    raise ValueError("Empty or invalid PDF")
                
                # 2. Clean text
                clean_text = self._clean_text(raw_text)
                
                # 3. Check cache
                text_hash = self._hash(clean_text)
                if text_hash in self._cache:
                    return self._cache[text_hash]
                
                print(f'[{datetime.now().strftime("%H:%M:%S")}] Before extracting with LLM')
                # 4. Extract with LLM (truncate to avoid token limit)
                # 50000 chars ≈ 12500 tokens, safe for most LLMs
                MAX_LLM_TEXT = 50000
                llm_text = clean_text[:MAX_LLM_TEXT] if len(clean_text) > MAX_LLM_TEXT else clean_text
                extracted = await self.llm.extract(llm_text)
                
                print(f'[{datetime.now().strftime("%H:%M:%S")}] After extracting with LLM')
                
                # 5. Get candidate name
                name = extracted.get("name") or self._extract_name_fallback(clean_text, filename)
                
                # 6. Save to DB (create new session for each document to avoid conflicts)
                async with self.session_factory() as session:
                    repo = self.repo_class(session)
                    candidate = await repo.create({
                        "name": name,
                        "email": extracted.get("email"),
                        "phone": extracted.get("phone"),
                        "current_role": extracted.get("current_role"),
                        "years_experience": extracted.get("years_experience"),
                        "skills": extracted.get("skills", []),
                        "education": extracted.get("education"),
                        "raw_cv_text": raw_text,
                        "summary": extracted.get("summary"),
                    })
                    await session.commit()
                
                # 7. Embed (use structured data for better semantic search)
                print(f'[{datetime.now().strftime("%H:%M:%S")}] Before embedding')
                embed_text = self._prepare_embed_text(extracted)
                vector_id = await self._embed_and_store(candidate.id, embed_text, extracted)
                
                print(f'[{datetime.now().strftime("%H:%M:%S")}] After embedding')
                
                result = ProcessingResult(
                    filename=filename,
                    candidate_id=candidate.id,
                    extracted=extracted,
                    vector_id=vector_id,
                    success=True
                )
                self._cache[text_hash] = result
                print(f'[{datetime.now().strftime("%H:%M:%S")}] After processing {filename}')
                return result
                
            except Exception as e:
                print(f'[{datetime.now().strftime("%H:%M:%S")}] Error processing {filename}: {str(e)}')
                return ProcessingResult(
                    filename=filename,
                    candidate_id=0,
                    extracted={},
                    vector_id=None,
                    success=False,
                    error=str(e)
                )
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text before LLM processing."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep essential punctuation
        text = re.sub(r'[^\w\s@.,:;()\-/+]', '', text)
        return text.strip()
    
    def _prepare_embed_text(self, extracted: dict) -> str:
        """
        Create optimized text for embedding.
        Uses structured data instead of raw text for better semantic search.
        """
        parts = []
        if extracted.get("name"):
            parts.append(f"Name: {extracted['name']}")
        if extracted.get("current_role"):
            parts.append(f"Role: {extracted['current_role']}")
        if extracted.get("skills"):
            skills = extracted["skills"][:10]  # Top 10 skills
            parts.append(f"Skills: {', '.join(skills)}")
        if extracted.get("summary"):
            parts.append(extracted["summary"])
        if extracted.get("years_experience"):
            parts.append(f"Experience: {extracted['years_experience']} years")
        return " | ".join(parts)
    
    async def _embed_and_store(
        self, 
        candidate_id: int, 
        text: str,
        metadata: dict
    ) -> str | None:
        """Create embedding and store in vector DB."""
        if not text:
            return None
        
        try:
            embedding = await self.embedder.embed_text(text)
            vector_id = f"candidate_{candidate_id}"
            
            success = self.vector.upsert([{
                "id": vector_id,
                "values": embedding,
                "metadata": {
                    "candidate_id": candidate_id,
                    "name": metadata.get("name"),
                    "skills": metadata.get("skills", [])[:5],
                    "current_role": metadata.get("current_role"),
                }
            }])
            
            return vector_id if success else None
        except Exception:
            return None
    
    def _extract_name_fallback(self, text: str, filename: str) -> str:
        """Fallback name extraction from text or filename."""
        lines = text.strip().split('\n')
        for line in lines[:5]:
            line = line.strip()
            if line and len(line) < 50 and not any(x in line.lower() for x in [
                'resume', 'cv', 'curriculum', 'contact', 'email', 'phone', 'address'
            ]):
                return line
        return filename.rsplit('.', 1)[0].replace('_', ' ').replace('-', ' ').title()
    
    def _hash(self, text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()
    
    def clear_cache(self):
        """Clear processing cache."""
        self._cache.clear()
