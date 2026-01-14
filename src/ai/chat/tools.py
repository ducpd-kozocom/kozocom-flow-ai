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


class SkillsGapInput(BaseModel):
    """Input for skills gap analysis."""
    severity_filter: str = Field(default="all", description="Filter by severity: 'critical', 'warning', or 'all'")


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

    async def analyze_skills_gap(severity_filter: str = "all") -> dict:
        """Analyze skills gap between technical debt and available candidates.
        
        This tool combines code review data (technical debt) with CV data (skills)
        to identify if the team has the right skills to address technical issues.
        """
        from .sql_executor import execute_sql_query
        
        # Step 1: Get technical debt from code review database
        severity_clause = ""
        if severity_filter == "critical":
            severity_clause = "WHERE severity = 'critical'"
        elif severity_filter == "warning":
            severity_clause = "WHERE severity = 'warning'"
        
        # Get breaking changes and recommendations
        breaking_changes_query = f"""
            SELECT file_path, entity_name, severity, recommendation 
            FROM breaking_changes 
            {severity_clause}
            ORDER BY severity DESC 
            LIMIT 50
        """
        breaking_result = await execute_sql_query(breaking_changes_query)
        
        # Get review comments for additional context
        comments_query = f"""
            SELECT file_path, severity, message 
            FROM review_comments 
            {severity_clause}
            ORDER BY severity DESC 
            LIMIT 50
        """
        comments_result = await execute_sql_query(comments_query)
        
        # Get PR stats
        pr_stats_query = """
            SELECT 
                COUNT(*) as total_prs,
                SUM(count_critical) as total_critical,
                SUM(count_warning) as total_warnings
            FROM pr_reviews
        """
        pr_stats = await execute_sql_query(pr_stats_query)
        
        # Step 2: Extract required skills from technical debt
        required_skills = set()
        tech_debt_summary = {
            "critical": [],
            "warning": [],
            "other": []
        }
        
        # Parse file paths and recommendations to infer required skills
        skill_keywords = {
            "python": ["python", ".py", "django", "flask", "fastapi"],
            "javascript": ["javascript", ".js", "react", "vue", "angular", "node"],
            "typescript": ["typescript", ".ts", ".tsx"],
            "java": ["java", ".java", "spring", "maven"],
            "sql": ["sql", "database", "query", "postgres", "mysql"],
            "docker": ["docker", "container", "kubernetes", "k8s"],
            "aws": ["aws", "amazon", "s3", "ec2", "lambda"],
            "api": ["api", "rest", "graphql", "endpoint"],
            "security": ["security", "auth", "authentication", "vulnerability"],
            "testing": ["test", "unittest", "pytest", "jest"],
            "ci/cd": ["ci", "cd", "pipeline", "github actions", "jenkins"],
            "react": ["react", ".jsx", ".tsx", "component"],
            "database": ["database", "migration", "schema", "model"],
        }
        
        if breaking_result.get("rows"):
            for row in breaking_result["rows"]:
                file_path = str(row[0]).lower() if row[0] else ""
                entity_name = str(row[1]).lower() if row[1] else ""
                severity = str(row[2]).lower() if row[2] else "other"
                recommendation = str(row[3]).lower() if row[3] else ""
                
                combined_text = f"{file_path} {entity_name} {recommendation}"
                
                # Infer required skills
                for skill, keywords in skill_keywords.items():
                    if any(kw in combined_text for kw in keywords):
                        required_skills.add(skill)
                
                # Categorize by severity
                if severity in tech_debt_summary:
                    tech_debt_summary[severity].append({
                        "file": row[0],
                        "issue": row[1],
                        "recommendation": row[3]
                    })
                else:
                    tech_debt_summary["other"].append({
                        "file": row[0],
                        "issue": row[1],
                        "recommendation": row[3]
                    })
        
        if comments_result.get("rows"):
            for row in comments_result["rows"]:
                file_path = str(row[0]).lower() if row[0] else ""
                message = str(row[2]).lower() if row[2] else ""
                combined_text = f"{file_path} {message}"
                
                for skill, keywords in skill_keywords.items():
                    if any(kw in combined_text for kw in keywords):
                        required_skills.add(skill)
        
        # Step 3: Get all candidates and their skills
        all_candidates = await candidates.list_all(limit=1000)
        available_skills = set()
        skill_coverage = {}  # skill -> list of candidates with that skill
        
        for c in all_candidates:
            candidate_skills = _get_skills(c)
            for skill in candidate_skills:
                skill_lower = skill.lower()
                available_skills.add(skill_lower)
                if skill_lower not in skill_coverage:
                    skill_coverage[skill_lower] = []
                skill_coverage[skill_lower].append({
                    "id": c.id,
                    "name": c.name,
                    "role": c.current_role
                })
        
        # Step 4: Analyze gaps
        skills_matched = []
        skills_gaps = []
        
        for req_skill in required_skills:
            # Check if any candidate has this skill or related skill
            matched = False
            matching_candidates = []
            
            for avail_skill, cands in skill_coverage.items():
                if req_skill in avail_skill or avail_skill in req_skill:
                    matched = True
                    matching_candidates.extend(cands)
            
            if matched:
                # Deduplicate candidates
                unique_candidates = {c["id"]: c for c in matching_candidates}
                skills_matched.append({
                    "skill": req_skill,
                    "candidates": list(unique_candidates.values())[:5],
                    "total_candidates": len(unique_candidates)
                })
            else:
                skills_gaps.append(req_skill)
        
        # Step 5: Build comprehensive result
        total_candidates = len(all_candidates)
        pr_data = pr_stats.get("rows", [[0, 0, 0]])[0] if pr_stats.get("rows") else [0, 0, 0]
        
        result = {
            "summary": {
                "total_candidates": total_candidates,
                "total_prs_reviewed": pr_data[0] if pr_data else 0,
                "critical_issues": pr_data[1] if len(pr_data) > 1 else 0,
                "warning_issues": pr_data[2] if len(pr_data) > 2 else 0,
                "skills_needed": len(required_skills),
                "skills_covered": len(skills_matched),
                "skills_gaps": len(skills_gaps),
                "coverage_percentage": round(len(skills_matched) / max(len(required_skills), 1) * 100, 1)
            },
            "technical_debt": {
                "critical_count": len(tech_debt_summary["critical"]),
                "warning_count": len(tech_debt_summary["warning"]),
                "critical_issues": tech_debt_summary["critical"][:10],
                "warning_issues": tech_debt_summary["warning"][:10]
            },
            "skills_analysis": {
                "required_skills": list(required_skills),
                "skills_matched": skills_matched,
                "skills_gaps": skills_gaps
            },
            "recommendation": _generate_recommendation(skills_matched, skills_gaps, tech_debt_summary)
        }
        
        return result

    def _generate_recommendation(matched, gaps, debt):
        """Generate actionable recommendation based on analysis."""
        if not gaps:
            return "Your team has the skills to address the identified technical debt. Prioritize critical issues first."
        
        gap_list = ", ".join(gaps[:5])
        if len(gaps) > 5:
            gap_list += f" and {len(gaps) - 5} more"
        
        critical_count = len(debt.get("critical", []))
        
        if critical_count > 0 and gaps:
            return f"Skills gap identified in: {gap_list}. Consider hiring or training for these skills to address {critical_count} critical issues."
        elif gaps:
            return f"Minor skills gap in: {gap_list}. Consider cross-training existing team members."
        else:
            return "Team is well-equipped to handle current technical debt."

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
        StructuredTool.from_function(coroutine=analyze_skills_gap, name="analyze_skills_gap",
            description="Analyze skills gap between technical debt and available candidates. Use for cross-feature questions like 'do we have skills to fix technical debt', 'can our team handle issues', 'skills needed vs available'.",
            args_schema=SkillsGapInput),
    ]

