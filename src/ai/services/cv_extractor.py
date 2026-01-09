# ============================================================
# src/ai/services/cv_extractor.py
# CV Extraction Service using LLM
# ============================================================

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.ai.llm.ollama import get_chat_model
from src.ai.llm.prompts import get_cv_extraction_prompt


class CVExtractor:
    """Service for extracting structured data from CV text."""

    def __init__(self):
        self.llm = get_chat_model(json_mode=True)

    async def extract(self, cv_text: str) -> dict[str, Any]:
        """
        Extract structured data from CV text.
        
        Args:
            cv_text: Raw CV/resume text
        
        Returns:
            Dictionary with extracted fields
        """
        system_prompt, user_prompt = get_cv_extraction_prompt(cv_text)

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        try:
            response = await self.llm.ainvoke(messages)
            result = self._parse_response(response.content)
            return result
        except Exception as e:
            raise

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

        return {
            "name": "Unknown",
            "email": None,
            "skills": [],
            "years_experience": None,
            "current_role": None,
        }

    async def extract_skills(self, cv_text: str) -> list[str]:
        """Extract only skills from CV."""
        result = await self.extract(cv_text)
        return result.get("skills", [])
