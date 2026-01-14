# ============================================================
# src/ai/pipeline/cv_pipeline.py
# High-Performance CV Processing Pipeline with Batch Processing
# ============================================================

from datetime import datetime
import asyncio
import hashlib
import re
import logging
from dataclasses import dataclass
from typing import Any

from src.db.models import Skill, Experience, Education, Project, Certification, RedFlag

logger = logging.getLogger(__name__)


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
    """High-performance CV processing pipeline with batch processing."""
    
    def __init__(
        self,
        pdf_extractor,
        llm_extractor,
        embedder,
        session_factory,
        repo_class,
        vector_client,
        max_concurrent: int = 5,
        llm_batch_size: int = 5,
        db_batch_size: int = 10,
        vector_batch_size: int = 20
    ):
        self.pdf = pdf_extractor
        self.llm = llm_extractor
        self.embedder = embedder
        self.session_factory = session_factory
        self.repo_class = repo_class
        self.vector = vector_client
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.llm_batch_size = llm_batch_size
        self.db_batch_size = db_batch_size
        self.vector_batch_size = vector_batch_size
        self._cache: dict[str, ProcessingResult] = {}
    
    async def process_batch(
        self, 
        files: list[tuple[str, bytes]]
    ) -> list[ProcessingResult]:
        """
        Process multiple CVs with optimized batch processing.
        """
        if not files:
            return []
        
        # Step 1: Parse all PDFs in parallel
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Parsing PDFs...')
        parse_tasks = [self._parse_pdf(name, content) for name, content in files]
        parse_results = await asyncio.gather(*parse_tasks, return_exceptions=True)
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] PDFs parsed.')
        
        valid_docs = []
        results = []
        for i, result in enumerate(parse_results):
            filename = files[i][0]
            if isinstance(result, Exception):
                results.append(ProcessingResult(
                    filename=filename, candidate_id=0, extracted={},
                    vector_id=None, success=False, error=str(result)
                ))
            elif result is None:
                results.append(ProcessingResult(
                    filename=filename, candidate_id=0, extracted={},
                    vector_id=None, success=False, error="Empty or invalid PDF"
                ))
            else:
                valid_docs.append((filename, result))
        
        if not valid_docs:
            return results
        
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Extracting data with LLM...')
        # Step 2: Extract with LLM in batches
        extracted_data = await self._batch_llm_extract(valid_docs)
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Extracted data extracted.')
        
        # Step 3: Validate extracted data - reject invalid CVs
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Validating extracted data...')
        validated_data = []
        for filename, raw_text, extracted in extracted_data:
            validation_error = self._validate_extraction(extracted, filename)
            if validation_error:
                results.append(ProcessingResult(
                    filename=filename, candidate_id=0, extracted=extracted,
                    vector_id=None, success=False, error=validation_error
                ))
            else:
                validated_data.append((filename, raw_text, extracted))
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Validated data validated.')
        
        if not validated_data:
            return results
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Error data: {len(results)}')
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Error data: {results}')
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Validated data: {len(validated_data)}')
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Inserting data to database...')
        # Step 4: Bulk insert to database (candidate + related tables)
        candidates = await self._batch_db_insert(validated_data)
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Data inserted to database.')
        
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Embedding data...')
        # Step 5: Batch embed and store vectors
        await self._batch_embed_store(candidates)
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Data embedded.')
        
        # Build final results
        for filename, candidate, extracted in candidates:
            results.append(ProcessingResult(
                filename=filename,
                candidate_id=candidate.id if candidate else 0,
                extracted=extracted,
                vector_id=f"candidate_{candidate.id}" if candidate else None,
                success=candidate is not None
            ))
        
        return results
    
    async def _parse_pdf(self, filename: str, content: bytes) -> str | None:
        """Parse PDF and clean text."""
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Parsing PDF: {filename}')
        async with self.semaphore:
            try:
                raw_text = self.pdf.extract_text(content)
                if not raw_text or len(raw_text) < 50:
                    return None
                return self._clean_text(raw_text)
            except Exception as e:
                logger.warning(f"PDF parse error for {filename}: {e}")
                return None
    
    async def _batch_llm_extract(
        self, 
        docs: list[tuple[str, str]]
    ) -> list[tuple[str, str, dict[str, Any]]]:
        """
        Extract data from multiple CVs using LLM with semaphore for continuous processing.
        
        Instead of waiting for entire batch to complete, this approach:
        - Starts all tasks at once (limited by semaphore)
        - As soon as one finishes, next one starts immediately
        - Results in better throughput than fixed batching
        """
        llm_semaphore = asyncio.Semaphore(self.llm_batch_size)
        
        async def extract_with_limit(filename: str, text: str) -> tuple[str, str, dict[str, Any]]:
            """Extract single CV with semaphore rate limiting."""
            async with llm_semaphore:
                try:
                    extracted = await self._extract_one(filename, text)
                    return (filename, text, extracted)
                except Exception as e:
                    logger.warning(f"LLM extract error for {filename}: {e}")
                    extracted = self._get_fallback_extraction(text, filename)
                    return (filename, text, extracted)
        
        # Launch all tasks at once - semaphore controls concurrency
        tasks = [extract_with_limit(filename, text) for filename, text in docs]
        results = await asyncio.gather(*tasks)
        
        return list(results)
    
    async def _extract_one(self, filename: str, text: str) -> dict[str, Any]:
        """Extract data from a single CV."""
        text_hash = self._hash(text)
        print(f'[DEBUG] [{datetime.now().strftime("%H:%M:%S")}] Extracting data with LLM: {filename}')
        if text_hash in self._cache:
            return self._cache[text_hash].extracted
        
        MAX_LLM_TEXT = 50000
        llm_text = text[:MAX_LLM_TEXT] if len(text) > MAX_LLM_TEXT else text
        return await self.llm.extract(llm_text)
    
    async def _batch_db_insert(
        self, 
        extracted_data: list[tuple[str, str, dict[str, Any]]]
    ) -> list[tuple[str, Any, dict[str, Any]]]:
        """Bulk insert candidates and related records to normalized tables."""
        results = []
        
        for i in range(0, len(extracted_data), self.db_batch_size):
            batch = extracted_data[i:i + self.db_batch_size]
            
            async with self.session_factory() as session:
                repo = self.repo_class(session)
                
                for filename, raw_text, extracted in batch:
                    try:
                        profile = extracted.get("profile", {})
                        name = profile.get("name") or self._extract_name_fallback(raw_text, filename)
                        
                        # Create candidate with core profile data
                        candidate = await repo.create({
                            "name": name,
                            "email": profile.get("email"),
                            "phone": profile.get("phone"),
                            "location": profile.get("location"),
                            "social_links": profile.get("social_links"),
                            "current_role": profile.get("current_role"),
                            "seniority_level": profile.get("seniority_level"),
                            "years_experience": profile.get("years_experience"),
                            "summary": profile.get("summary"),
                            "spoken_languages": profile.get("spoken_languages"),
                            "availability": profile.get("availability"),
                            "risk_summary": extracted.get("risk_summary"),
                            "raw_cv_text": raw_text,
                        })
                        await session.flush()  # Get candidate.id
                        
                        # Insert skills
                        for skill in extracted.get("skills", []):
                            if isinstance(skill, dict):
                                session.add(Skill(
                                    candidate_id=candidate.id,
                                    category=skill.get("category", "tool"),
                                    name=skill.get("name", "Unknown"),
                                    proficiency=skill.get("proficiency")
                                ))
                        
                        # Insert experiences
                        for exp in extracted.get("experiences", []):
                            session.add(Experience(
                                candidate_id=candidate.id,
                                company=exp.get("company"),
                                role=exp.get("role"),
                                start_date=exp.get("start_date"),
                                end_date=exp.get("end_date"),
                                duration_months=exp.get("duration_months"),
                                technologies=exp.get("technologies", []),
                                achievements=exp.get("achievements", [])
                            ))
                        
                        # Insert education
                        for edu in extracted.get("education", []):
                            session.add(Education(
                                candidate_id=candidate.id,
                                degree=edu.get("degree"),
                                field=edu.get("field"),
                                institution=edu.get("institution"),
                                graduation_year=edu.get("graduation_year")
                            ))
                        
                        # Insert projects
                        for proj in extracted.get("projects", []):
                            session.add(Project(
                                candidate_id=candidate.id,
                                name=proj.get("name"),
                                description=proj.get("description"),
                                technologies=proj.get("technologies", []),
                                role=proj.get("role"),
                                outcome=proj.get("outcome")
                            ))
                        
                        # Insert certifications
                        for cert in extracted.get("certifications", []):
                            if isinstance(cert, dict):
                                session.add(Certification(
                                    candidate_id=candidate.id,
                                    name=cert.get("name", "Unknown"),
                                    issuer=cert.get("issuer"),
                                    year=cert.get("year")
                                ))
                            elif isinstance(cert, str):
                                session.add(Certification(
                                    candidate_id=candidate.id,
                                    name=cert
                                ))
                        
                        # Insert red flags
                        for flag in extracted.get("red_flags", []):
                            session.add(RedFlag(
                                candidate_id=candidate.id,
                                type=flag.get("type", "unknown"),
                                severity=flag.get("severity", "low"),
                                evidence=flag.get("evidence")
                            ))
                        
                        results.append((filename, candidate, extracted))
                        
                    except Exception as e:
                        logger.warning(f"DB insert error for {filename}: {e}")
                        results.append((filename, None, extracted))
                
                await session.commit()
        
        return results
    
    async def _batch_embed_store(
        self, 
        candidates: list[tuple[str, Any, dict[str, Any]]]
    ) -> None:
        """Batch create embeddings and store in vector DB."""
        valid = [(f, c, e) for f, c, e in candidates if c is not None]
        if not valid:
            return
        
        for i in range(0, len(valid), self.vector_batch_size):
            batch = valid[i:i + self.vector_batch_size]
            embed_texts = [self._prepare_embed_text(e) for _, _, e in batch]
            
            try:
                embeddings = await self.embedder.embed_batch(embed_texts)
            except Exception:
                embeddings = []
                for text in embed_texts:
                    try:
                        emb = await self.embedder.embed_text(text)
                        embeddings.append(emb)
                    except Exception:
                        embeddings.append(None)
            
            vectors = []
            for j, (_, candidate, extracted) in enumerate(batch):
                if j < len(embeddings) and embeddings[j] is not None:
                    vectors.append({
                        "id": f"candidate_{candidate.id}",
                        "values": embeddings[j],
                        "metadata": {
                            "candidate_id": candidate.id,
                            "name": extracted.get("profile", {}).get("name"),
                            "skills": self._flatten_skills(extracted.get("skills", []))[:10],
                            "current_role": extracted.get("profile", {}).get("current_role"),
                        }
                    })
            
            if vectors:
                try:
                    self.vector.upsert(vectors)
                except Exception as e:
                    logger.warning(f"Vector upsert error: {e}")
    
    def _flatten_skills(self, skills: list | dict) -> list[str]:
        """Flatten skills to a list of names."""
        if isinstance(skills, dict):
            # Old format with categories
            flat = []
            for category in skills.values():
                if isinstance(category, list):
                    flat.extend(category)
            return flat
        if isinstance(skills, list):
            # New format - array of objects
            return [s.get("name") if isinstance(s, dict) else s for s in skills]
        return []
    
    def _prepare_embed_text(self, extracted: dict) -> str:
        """Create optimized text for embedding."""
        parts = []
        profile = extracted.get("profile", {})
        
        if profile.get("name"):
            parts.append(f"Name: {profile['name']}")
        if profile.get("current_role"):
            parts.append(f"Role: {profile['current_role']}")
        if profile.get("seniority_level"):
            parts.append(f"Level: {profile['seniority_level']}")
        
        skills = self._flatten_skills(extracted.get("skills", []))
        if skills:
            parts.append(f"Skills: {', '.join(skills[:10])}")
        
        if profile.get("summary"):
            parts.append(profile["summary"])
        if profile.get("years_experience"):
            parts.append(f"Experience: {profile['years_experience']} years")
        
        return " | ".join(parts) if parts else "Unknown candidate"
    
    def _get_fallback_extraction(self, text: str, filename: str) -> dict[str, Any]:
        """Generate fallback extraction when LLM fails."""
        return {
            "profile": {
                "name": self._extract_name_fallback(text, filename),
                "email": None,
                "phone": None,
                "location": None,
                "social_links": {},
                "current_role": None,
                "years_experience": None,
                "summary": None
            },
            "skills": [],
            "experiences": [],
            "education": [],
            "certifications": [],
            "projects": [],
            "red_flags": []
        }
    
    def _validate_extraction(self, extracted: dict[str, Any], filename: str) -> str | None:
        """
        Validate extracted CV data. Returns error message if invalid, None if valid.
        
        Validation Rules:
        - Must have a valid name (not "Unknown", not empty)
        - Must have at least some content (skills OR experience OR education)
        """
        profile = extracted.get("profile", {})
        
        # Check for valid name
        name = profile.get("name")
        if not name:
            return "Missing candidate name"
        
        # Reject generic/fallback names
        invalid_names = ["unknown", "n/a", "na", "none", "null", ""]
        if name.lower().strip() in invalid_names:
            return f"Invalid candidate name: '{name}'"
        
        # Name should be at least 2 characters
        if len(name.strip()) < 2:
            return f"Name too short: '{name}'"
        
        # Check for at least some meaningful content
        skills = extracted.get("skills", [])
        experiences = extracted.get("experiences", [])
        education = extracted.get("education", [])
        projects = extracted.get("projects", [])
        
        has_skills = len(skills) > 0
        has_experience = len(experiences) > 0
        has_education = len(education) > 0
        has_projects = len(projects) > 0
        
        if not any([has_skills, has_experience, has_education, has_projects]):
            return "CV has no extractable content (no skills, experience, education, or projects)"
        
        # All validations passed
        logger.info(f"CV validation passed for {filename}: name='{name}', "
                   f"skills={len(skills)}, exp={len(experiences)}, edu={len(education)}")
        return None
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s@.,:;()\-/+]', '', text)
        return text.strip()
    
    def _extract_name_fallback(self, text: str, filename: str) -> str:
        """Fallback name extraction."""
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
