# ============================================================
# src/ai/services/cv_extractor.py
# CV Extraction Service using LLM
# ============================================================

import asyncio
import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.ai.llm.gemini import get_chat_model
from src.ai.llm.prompts import get_cv_extraction_prompt


class CVExtractor:
    """Service for extracting structured data from CV text."""

    def __init__(self, max_retries: int = 3, initial_delay: float = 8.0):
        self.llm = get_chat_model(json_mode=True)
        self.max_retries = max_retries
        self.initial_delay = initial_delay

    async def extract(self, cv_text: str) -> dict[str, Any]:
        """
        Extract structured data from CV text with retry logic for rate limits.
        
        Args:
            cv_text: Raw CV/resume text
        
        Returns:
            Dictionary with extracted fields matching normalized schema
        """
        system_prompt, user_prompt = get_cv_extraction_prompt(cv_text)

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await self.llm.ainvoke(messages)
                result = self._parse_response(response.content)
                return result
            except Exception as e:
                last_error = e
                error_str = str(e)
                
                # Check if it's a rate limit error (429)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    if attempt < self.max_retries:
                        # Exponential backoff: 8s, 16s, 32s
                        delay = self.initial_delay * (2 ** attempt)
                        await asyncio.sleep(delay)
                        continue
                
                # For non-rate-limit errors, raise immediately
                raise
        
        # If we exhausted all retries, raise the last error
        raise last_error

    def _parse_response(self, response_text: str) -> dict[str, Any]:
        """Parse JSON from LLM response."""
        # Try direct parse
        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            pass

        # Try extract from markdown
        if "```json" in response_text:
            start = response_text.find("```json") + 7
            end = response_text.find("```", start)
            if end > start:
                try:
                    return json.loads(response_text[start:end].strip())
                except json.JSONDecodeError:
                    pass

        # Try find JSON object
        start = response_text.find("{")
        end = response_text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(response_text[start:end])
            except json.JSONDecodeError:
                pass

        # Return fallback with normalized schema structure
        return {
            "profile": {
                "name": "Unknown",
                "email": None,
                "phone": None,
                "location": None,
                "social_links": {
                    "linkedin": None,
                    "github": None,
                    "portfolio": None,
                    "other": []
                },
                "current_role": None,
                "seniority_level": "unknown",
                "years_experience": None,
                "summary": None,
                "spoken_languages": [],
                "availability": None
            },
            "skills": [],
            "experiences": [],
            "education": [],
            "certifications": [],
            "projects": [],
            "red_flags": [],
            "risk_summary": None
        }

    async def extract_skills(self, cv_text: str) -> list[str]:
        """Extract only skills from CV as flat list."""
        result = await self.extract(cv_text)
        skills = result.get("skills", [])
        
        # Handle array of skill objects
        if skills and isinstance(skills[0], dict):
            return [s.get("name", "") for s in skills if s.get("name")]
        
        return skills
