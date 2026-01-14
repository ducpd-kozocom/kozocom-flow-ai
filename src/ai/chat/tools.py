# src/ai/chat/tools.py
"""Database Tools for Chat Agent."""

import logging
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Tool Input Schemas
# ═══════════════════════════════════════════════════════════════════════════════

class EmptyInput(BaseModel):
    """No input required."""
    pass


class NameInput(BaseModel):
    name: str = Field(description="Name or partial name to search")


class SkillInput(BaseModel):
    skill: str = Field(description="Skill to search for")
    limit: int = Field(default=10, description="Max results")


class SearchInput(BaseModel):
    query: str = Field(description="Natural language search query")
    limit: int = Field(default=5, description="Max results")


class IdInput(BaseModel):
    candidate_id: int = Field(description="Candidate ID")


class LimitInput(BaseModel):
    limit: int = Field(default=20, description="Max results")


class SQLQueryInput(BaseModel):
    query: str = Field(description="SQL SELECT query to execute against code review database")


def _get_skills(c) -> list[str]:
    """Safely get skills from candidate (handles both attribute styles)."""
    if hasattr(c, 'get_all_skills_flat'):
        return c.get_all_skills_flat()
    if hasattr(c, 'skill_records') and c.skill_records:
        return [s.name for s in c.skill_records]
    if hasattr(c, 'skills') and c.skills:
        return c.skills if isinstance(c.skills, list) else []
    return []


# ═══════════════════════════════════════════════════════════════════════════════
# Tool Factory
# ═══════════════════════════════════════════════════════════════════════════════

def create_tools(candidates, jobs, vector) -> list[StructuredTool]:
    """Create LangChain tools from repositories."""
    
    async def get_count() -> dict:
        all_c = await candidates.list_all(limit=10000)
        return {"count": len(all_c)}
    
    async def get_all(limit: int = 20) -> dict:
        all_c = await candidates.list_all(limit=limit)
        return {"candidates": [
            {"id": c.id, "name": c.name, "role": c.current_role, 
             "skills": _get_skills(c)[:5], "years": c.years_experience}
            for c in all_c
        ], "count": len(all_c)}
    
    async def search_name(name: str) -> dict:
        all_c = await candidates.list_all(limit=1000)
        matches = [
            {"id": c.id, "name": c.name, "email": c.email, "role": c.current_role,
             "skills": _get_skills(c), "years": c.years_experience, "summary": c.summary}
            for c in all_c if name.lower() in c.name.lower()
        ]
        return {"candidates": matches, "count": len(matches)}
    
    async def search_skill(skill: str, limit: int = 10) -> dict:
        all_c = await candidates.list_all(limit=1000)
        matches = []
        for c in all_c:
            skills = _get_skills(c)
            if skill.lower() in [s.lower() for s in skills]:
                matches.append({
                    "id": c.id, "name": c.name, "skills": skills, "role": c.current_role
                })
            if len(matches) >= limit:
                break
        return {"candidates": matches, "count": len(matches)}
    
    async def get_exp_stats() -> dict:
        all_c = await candidates.list_all(limit=1000)
        exp = [c.years_experience for c in all_c if c.years_experience]
        if not exp:
            return {"avg": 0, "min": 0, "max": 0, "count": 0}
        return {"avg": round(sum(exp)/len(exp), 1), "min": min(exp), "max": max(exp), "count": len(exp)}
    
    async def get_top_skills(limit: int = 10) -> dict:
        all_c = await candidates.list_all(limit=1000)
        counts: dict[str, int] = {}
        for c in all_c:
            for s in _get_skills(c):
                counts[s.lower()] = counts.get(s.lower(), 0) + 1
        top = sorted(counts.items(), key=lambda x: -x[1])[:limit]
        return {"skills": [{"skill": s, "count": c} for s, c in top]}
    
    async def semantic_search(query: str, limit: int = 5) -> dict:
        try:
            matches = await vector.search_similar(query=query, top_k=limit)
            results = []
            for m in matches:
                cid = m.get("candidate_id")
                if cid:
                    c = await candidates.get_by_id(int(cid))
                    if c:
                        results.append({"id": c.id, "name": c.name, "role": c.current_role,
                                       "skills": _get_skills(c)[:5], "score": round(m.get("score", 0), 3)})
            return {"candidates": results}
        except Exception as e:
            return {"error": str(e), "candidates": []}
    
    async def get_jobs() -> dict:
        all_j = await jobs.list_active(limit=100)
        return {"jobs": [{"id": j.id, "title": j.title, "skills": j.required_skills} for j in all_j]}
    
    async def get_detail(candidate_id: int) -> dict:
        c = await candidates.get_by_id(candidate_id)
        if not c:
            return {"error": f"Not found: {candidate_id}"}
        return {
            "id": c.id, "name": c.name, "email": c.email, "phone": c.phone,
            "role": c.current_role, "skills": _get_skills(c), "years": c.years_experience,
            "summary": c.summary,
            "experiences": [e.to_dict() for e in c.experiences] if hasattr(c, 'experiences') and c.experiences else [],
            "education": [e.to_dict() for e in c.education_records] if hasattr(c, 'education_records') and c.education_records else [],
        }

    async def execute_code_review_sql(query: str) -> dict:
        """Execute SQL query on code review database."""
        from .sql_executor import execute_sql_query
        return await execute_sql_query(query)

    return [
        StructuredTool.from_function(coroutine=get_count, name="get_candidate_count",
            description="Get total number of candidates. Use for 'how many', 'count', 'total'.",
            args_schema=EmptyInput),
        StructuredTool.from_function(coroutine=get_all, name="get_all_candidates",
            description="List all candidates with summary info. Use for 'show all', 'list candidates'.",
            args_schema=LimitInput),
        StructuredTool.from_function(coroutine=search_name, name="search_by_name",
            description="Find candidate by name. Use for 'about John', 'find Dev Pham'.",
            args_schema=NameInput),
        StructuredTool.from_function(coroutine=search_skill, name="search_by_skill",
            description="Find candidates with a skill. Use for 'with Python', 'knows React'.",
            args_schema=SkillInput),
        StructuredTool.from_function(coroutine=get_exp_stats, name="get_experience_stats",
            description="Get experience statistics (avg/min/max years).",
            args_schema=EmptyInput),
        StructuredTool.from_function(coroutine=get_top_skills, name="get_top_skills",
            description="Get most common skills across candidates.",
            args_schema=LimitInput),
        StructuredTool.from_function(coroutine=semantic_search, name="semantic_search",
            description="AI-powered search for complex queries like 'best for startup', 'senior cloud expert'.",
            args_schema=SearchInput),
        StructuredTool.from_function(coroutine=get_jobs, name="get_jobs",
            description="List active job postings.",
            args_schema=EmptyInput),
        StructuredTool.from_function(coroutine=get_detail, name="get_candidate_detail",
            description="Get full details for a specific candidate by ID.",
            args_schema=IdInput),
        StructuredTool.from_function(coroutine=execute_code_review_sql, name="execute_code_review_sql",
            description="Execute SQL query on code review database. Use for questions about code reviews, PRs, breaking changes, repos. Available tables: repositories, pr_reviews, breaking_changes, review_comments.",
            args_schema=SQLQueryInput),
    ]

