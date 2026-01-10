# ============================================================
# src/api/routes/chat.py
# Smart Chat Endpoints with MCP Database Integration
# ============================================================

from typing import Any
import json
import logging

logger = logging.getLogger(__name__)

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.api.deps import CandidateRepo, JobRepo, VectorServiceDep
from src.ai.llm.gemini import get_chat_model
from langchain_core.messages import HumanMessage, SystemMessage


router = APIRouter(prefix="/chat", tags=["Smart Chat"])


# ─────────────────────────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────────────────────────
class ChatQueryRequest(BaseModel):
    """Request for smart chat query."""
    message: str = Field(..., min_length=1, description="User message")
    conversation_id: str | None = Field(None, description="Optional conversation ID")


class ChatQueryResponse(BaseModel):
    """Response from smart chat."""
    message: str
    data: dict[str, Any] | None = None
    sources: list[str] | None = None


# ─────────────────────────────────────────────────────────────
# SMART CHAT TOOLS (MCP-style)
# ─────────────────────────────────────────────────────────────
class DatabaseTools:
    """Database query tools for the smart assistant."""
    
    def __init__(self, candidate_repo, job_repo, vector_service):
        self.candidates = candidate_repo
        self.jobs = job_repo
        self.vector = vector_service
    
    async def get_candidate_count(self) -> dict:
        """Get total number of candidates."""
        candidates = await self.candidates.list_all(limit=10000)
        return {"count": len(candidates), "tool": "get_candidate_count"}
    
    async def get_all_candidates_summary(self, limit: int = 20) -> dict:
        """Get summary of all candidates."""
        all_candidates = await self.candidates.list_all(limit=limit)
        candidates_list = [
            {
                "id": c.id, 
                "name": c.name, 
                "current_role": c.current_role,
                "skills": c.skills[:5] if c.skills else [],
                "years_experience": c.years_experience
            }
            for c in all_candidates
        ]
        return {"candidates": candidates_list, "count": len(candidates_list), "tool": "get_all_candidates_summary"}
    
    async def get_candidate_by_name(self, name: str) -> dict:
        """Find candidate by name (partial match)."""
        all_candidates = await self.candidates.list_all(limit=1000)
        name_lower = name.lower()
        matching = [
            {
                "id": c.id, 
                "name": c.name, 
                "email": c.email,
                "current_role": c.current_role,
                "skills": c.skills or [],
                "years_experience": c.years_experience,
                "summary": c.summary
            }
            for c in all_candidates
            if name_lower in c.name.lower()
        ]
        return {"candidates": matching, "count": len(matching), "search_name": name, "tool": "get_candidate_by_name"}
    
    async def get_candidates_by_skill(self, skill: str, limit: int = 10) -> dict:
        """Find candidates with a specific skill."""
        all_candidates = await self.candidates.list_all(limit=1000)
        matching = [
            {"id": c.id, "name": c.name, "skills": c.skills, "current_role": c.current_role}
            for c in all_candidates
            if c.skills and skill.lower() in [s.lower() for s in c.skills]
        ][:limit]
        return {"candidates": matching, "count": len(matching), "skill": skill, "tool": "get_candidates_by_skill"}
    
    async def get_experience_stats(self) -> dict:
        """Get experience statistics for all candidates."""
        all_candidates = await self.candidates.list_all(limit=1000)
        experiences = [c.years_experience for c in all_candidates if c.years_experience]
        if not experiences:
            return {"average": 0, "min": 0, "max": 0, "count": 0}
        return {
            "average": round(sum(experiences) / len(experiences), 1),
            "min": min(experiences),
            "max": max(experiences),
            "count": len(experiences),
            "tool": "get_experience_stats"
        }
    
    async def get_top_skills(self, limit: int = 10) -> dict:
        """Get the most common skills across all candidates."""
        all_candidates = await self.candidates.list_all(limit=1000)
        skill_counts: dict[str, int] = {}
        for c in all_candidates:
            if c.skills:
                for skill in c.skills:
                    skill_lower = skill.lower()
                    skill_counts[skill_lower] = skill_counts.get(skill_lower, 0) + 1
        
        sorted_skills = sorted(skill_counts.items(), key=lambda x: x[1], reverse=True)[:limit]
        return {"skills": [{"skill": s, "count": c} for s, c in sorted_skills], "tool": "get_top_skills"}
    
    async def search_candidates_semantic(self, query: str, limit: int = 5) -> dict:
        """Semantic search for candidates using vector database."""
        try:
            matches = await self.vector.search_similar(query=query, top_k=limit)
            results = []
            for match in matches:
                candidate_id = match.get("candidate_id")
                if candidate_id:
                    candidate = await self.candidates.get_by_id(int(candidate_id))
                    if candidate:
                        results.append({
                            "id": candidate.id,
                            "name": candidate.name,
                            "current_role": candidate.current_role,
                            "skills": candidate.skills[:5] if candidate.skills else [],
                            "score": round(match.get("score", 0), 3)
                        })
            return {"candidates": results, "tool": "search_candidates_semantic"}
        except Exception as e:
            logger.warning(f"Semantic search failed: {e}")
            return {"error": str(e), "candidates": [], "tool": "search_candidates_semantic"}
    
    async def get_job_descriptions(self) -> dict:
        """Get all active job descriptions."""
        jobs = await self.jobs.list_active(limit=100)
        return {
            "jobs": [{"id": j.id, "title": j.title, "required_skills": j.required_skills} for j in jobs],
            "count": len(jobs),
            "tool": "get_job_descriptions"
        }


# ─────────────────────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────
CHAT_SYSTEM_PROMPT = """You are a smart HR assistant that helps users analyze candidate data.
You have access to a database of CVs and can answer questions about candidates.

When users ask questions, analyze the context provided and give helpful, accurate answers.
If data is provided, use it to answer. Be concise but informative.

CONTEXT:
{context}

Answer the user's question based on this data. If the data doesn't contain enough information,
say so clearly. Format numbers nicely and highlight key insights."""


# ─────────────────────────────────────────────────────────────
# QUERY ROUTING
# ─────────────────────────────────────────────────────────────
def detect_query_intent(message: str) -> list[str]:
    """Detect which tools to use based on the user's message."""
    message_lower = message.lower()
    tools = []
    
    # Name-based search (check for capitalized words that might be names)
    name = extract_name_from_query(message)
    if name:
        tools.append("get_candidate_by_name")
    
    # Count queries
    if any(word in message_lower for word in ["how many", "count", "total", "number of"]):
        if "candidate" in message_lower or "cv" in message_lower:
            tools.append("get_candidate_count")
    
    # List all candidates
    if any(phrase in message_lower for phrase in ["list all", "show all", "all candidates", "everyone"]):
        tools.append("get_all_candidates_summary")
    
    # Skill search
    if any(word in message_lower for word in ["with", "know", "have", "skill"]):
        tools.append("get_candidates_by_skill")
    
    # Experience stats
    if any(word in message_lower for word in ["experience", "years", "average"]):
        tools.append("get_experience_stats")
    
    # Top skills
    if any(word in message_lower for word in ["popular", "common", "top skill", "most used"]):
        tools.append("get_top_skills")
    
    # Semantic search (for complex queries) - only if API key works
    if any(word in message_lower for word in ["find", "search", "best for", "candidates for"]):
        tools.append("search_candidates_semantic")
    
    # Job descriptions
    if "job" in message_lower and any(word in message_lower for word in ["list", "show", "get", "what"]):
        tools.append("get_job_descriptions")
    
    # Default to all candidates summary if no specific intent detected
    if not tools:
        tools.append("get_all_candidates_summary")
        tools.append("get_candidate_count")
    
    return tools


def extract_name_from_query(message: str) -> str | None:
    """Extract a person's name from the query."""
    import re
    
    # Common patterns for name queries
    patterns = [
        r"(?:about|for|of|is|does|can|info on)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",  # "about Dev Pham"
        r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)",  # "Dev Pham" (multi-word capitalized)
    ]
    
    for pattern in patterns:
        match = re.search(pattern, message)
        if match:
            name = match.group(1).strip()
            # Filter out common non-name words
            if name.lower() not in ["python", "java", "react", "node", "sql", "aws", "docker"]:
                return name
    
    return None


def extract_skill_from_query(message: str) -> str | None:
    """Extract skill name from query like 'candidates with Python'."""
    message_lower = message.lower()
    
    # Common skill keywords
    skills = ["python", "javascript", "java", "react", "node", "sql", "aws", "docker", 
              "kubernetes", "typescript", "go", "rust", "c++", "c#", "ruby", "php",
              "fastapi", "django", "flask", "vue", "angular", "mongodb", "postgresql",
              "excel", "powerpoint", "word", "figma", "photoshop", "illustrator"]
    
    for skill in skills:
        if skill in message_lower:
            return skill
    
    # Try to extract after "with" or "know"
    for keyword in ["with ", "know ", "using ", "in ", "skill "]:
        if keyword in message_lower:
            idx = message_lower.index(keyword) + len(keyword)
            remaining = message_lower[idx:].split()[0] if idx < len(message_lower) else None
            if remaining and len(remaining) > 1:
                return remaining.strip(",.?!")
    
    return None



# ─────────────────────────────────────────────────────────────
# ENDPOINT
# ─────────────────────────────────────────────────────────────
@router.post("/query", response_model=ChatQueryResponse)
async def chat_query(
    request: ChatQueryRequest,
    candidate_repo: CandidateRepo,
    job_repo: JobRepo,
    vector_service: VectorServiceDep,
):
    """
    Smart chat endpoint that can query the database and vector store.
    
    Examples:
    - "How many candidates do we have?"
    - "Find candidates with Python experience"
    - "Show me the top skills in our database"
    - "What's the average years of experience?"
    """
    try:
        tools = DatabaseTools(candidate_repo, job_repo, vector_service)
        
        # Detect intent and gather data
        intents = detect_query_intent(request.message)
        context_data = {}
        sources = []
        
        for intent in intents:
            if intent == "get_candidate_count":
                data = await tools.get_candidate_count()
                context_data["candidate_count"] = data
                sources.append("Candidate Database")
            
            elif intent == "get_candidate_by_name":
                name = extract_name_from_query(request.message)
                if name:
                    data = await tools.get_candidate_by_name(name)
                    context_data["name_search"] = data
                    sources.append("Candidate Database")
            
            elif intent == "get_all_candidates_summary":
                data = await tools.get_all_candidates_summary(20)
                context_data["all_candidates"] = data
                sources.append("Candidate Database")
                
            elif intent == "get_candidates_by_skill":
                skill = extract_skill_from_query(request.message)
                if skill:
                    data = await tools.get_candidates_by_skill(skill)
                    context_data["skill_search"] = data
                    sources.append("Candidate Database")
                    
            elif intent == "get_experience_stats":
                data = await tools.get_experience_stats()
                context_data["experience_stats"] = data
                sources.append("Candidate Database")
                
            elif intent == "get_top_skills":
                data = await tools.get_top_skills(10)
                context_data["top_skills"] = data
                sources.append("Candidate Database")
                
            elif intent == "search_candidates_semantic":
                data = await tools.search_candidates_semantic(request.message, 5)
                context_data["semantic_search"] = data
                sources.append("Vector Database")
                
            elif intent == "get_job_descriptions":
                data = await tools.get_job_descriptions()
                context_data["jobs"] = data
                sources.append("Job Database")
        
        # Generate response using LLM
        llm = get_chat_model()
        
        context_str = json.dumps(context_data, indent=2)
        system_prompt = CHAT_SYSTEM_PROMPT.format(context=context_str)
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=request.message)
        ]
        
        response = await llm.ainvoke(messages)
        
        return ChatQueryResponse(
            message=response.content,
            data=context_data if context_data else None,
            sources=list(set(sources)) if sources else None
        )
        
    except Exception as e:
        raise HTTPException(500, f"Chat query failed: {str(e)}")
