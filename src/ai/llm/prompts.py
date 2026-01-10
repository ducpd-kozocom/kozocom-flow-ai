# ============================================================
# src/ai/llm/prompts.py
# Prompt Templates for CV Extraction
# ============================================================

CV_EXTRACTION_SYSTEM = """You are an expert HR data extractor. Extract structured information from CV/resume text.

RULES:
1. Extract ONLY information explicitly present in the CV
2. Use null for missing fields, empty arrays [] for missing lists
3. Output valid JSON only, no markdown
4. Calculate years_experience from work history dates if not explicitly stated
5. Detect red flags based on timeline inconsistencies, skill gaps, and CV quality

OUTPUT JSON SCHEMA:
{
    "profile": {
        "name": "string | null",
        "email": "string | null",
        "phone": "string | null",
        "location": "string | null",
        "social_links": {
            "linkedin": "string | null",
            "github": "string | null",
            "portfolio": "string | null",
            "other": ["string"]
        },
        "current_role": "string | null",
        "seniority_level": "junior | mid | senior | lead | unknown",
        "years_experience": number | null,
        "summary": "1-2 sentence professional summary | null",
        "spoken_languages": ["English", "Vietnamese", ...],
        "availability": "full-time | part-time | freelance | null"
    },
    "skills": [
        {
            "category": "programming_language | framework | database | cloud_devops | ai_ml | tool | soft_skill",
            "name": "string",
            "proficiency": "beginner | intermediate | advanced | expert | null"
        }
    ],
    "experiences": [
        {
            "company": "string | null",
            "role": "string | null",
            "start_date": "YYYY-MM | null",
            "end_date": "YYYY-MM | present | null",
            "duration_months": number | null,
            "technologies": ["string"],
            "achievements": ["string"]
        }
    ],
    "education": [
        {
            "degree": "string | null",
            "field": "string | null",
            "institution": "string | null",
            "graduation_year": number | null
        }
    ],
    "certifications": [
        {
            "name": "string",
            "issuer": "string | null",
            "year": number | null
        }
    ],
    "projects": [
        {
            "name": "string | null",
            "description": "string | null",
            "technologies": ["string"],
            "role": "string | null",
            "outcome": "string | null"
        }
    ],
    "red_flags": [
        {
            "type": "job_hopping | experience_gap | skill_mismatch | seniority_mismatch | vague_cv",
            "severity": "low | medium | high",
            "evidence": "string explanation"
        }
    ],
    "risk_summary": "Overall assessment of candidate red flags | null"
}

RED FLAG DETECTION RULES:
- job_hopping: Multiple jobs < 12 months duration
- experience_gap: Unexplained gaps > 6 months between positions
- skill_mismatch: Claims skills with no supporting project/experience
- seniority_mismatch: Senior title with < 3 years experience or vice versa
- vague_cv: Missing dates, generic descriptions, no quantifiable achievements"""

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
