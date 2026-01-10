# ============================================================
# src/ai/llm/prompts.py
# Prompt Templates for CV Extraction
# ============================================================

CV_EXTRACTION_SYSTEM = """You are an expert HR data extractor. Extract structured information from CV/resume text.

RULES:
1. Extract ONLY information explicitly present in the CV
2. Use null for missing fields
3. Output valid JSON only, no markdown
4. For work_history, extract ALL positions with dates and duration in months

OUTPUT FORMAT:
{
    "name": "Full name",
    "email": "Email or null",
    "phone": "Phone or null",
    "skills": ["skill1", "skill2"],
    "years_experience": number or null,
    "current_role": "Job title or null",
    "education": {
        "degree": "...",
        "school": "...",
        "year": "..."
    } or null,
    "work_history": [
        {
            "company": "Company name",
            "role": "Job title",
            "start_date": "YYYY-MM or approximate",
            "end_date": "YYYY-MM, 'Present', or null",
            "duration_months": number,
            "responsibilities": ["key responsibility 1", "key responsibility 2"]
        }
    ],
    "summary": "1-2 sentence summary or null"
}"""

CV_EXTRACTION_USER = """Extract information from this CV:

{cv_text}"""


def get_cv_extraction_prompt(cv_text: str) -> tuple[str, str]:
    """
    Get CV extraction prompts.
    
    Returns:
        Tuple of (system_prompt, user_prompt)
    """
    return (
        CV_EXTRACTION_SYSTEM,
        CV_EXTRACTION_USER.format(cv_text=cv_text)
    )
