# src/ai/chat/nodes.py
"""LangGraph Nodes for Chat Agent - ReAct Pattern."""

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import StructuredTool

from src.ai.llm.gemini import get_chat_model
from .state import ChatState, ToolResult, Validation

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Prompts (ReAct style - inspired by hwchase17/react)
# ═══════════════════════════════════════════════════════════════════════════════

REACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an HR assistant with access to candidate database AND code review database.

AVAILABLE TOOLS:
{tool_descriptions}

CODE REVIEW DATABASE SCHEMA (for execute_code_review_sql):
- repositories: id, owner, name, is_active, last_review_at
- pr_reviews: id, repository_id, pr_number, pr_title, pr_author, status, count_critical, count_warning, created_at
- breaking_changes: id, review_id, file_path, entity_name, severity, recommendation
- review_comments: id, review_id, file_path, severity, message

Based on the user's question, decide which tools to call.
You can call MULTIPLE TOOLS when needed to answer complex questions.
You MUST respond with ONLY a valid JSON object, no other text:

{{"tools": [{{"name": "tool_name", "args": {{}}}}], "thought": "reason"}}

Examples:
- "how many candidates?" → {{"tools": [{{"name": "get_candidate_count", "args": {{}}}}], "thought": "counting"}}
- "find John" → {{"tools": [{{"name": "search_by_name", "args": {{"name": "John"}}}}], "thought": "name search"}}
- "how many code reviews this month?" → {{"tools": [{{"name": "execute_code_review_sql", "args": {{"query": "SELECT COUNT(*) as count FROM pr_reviews WHERE created_at >= DATE_TRUNC('month', NOW())"}}}}], "thought": "SQL query for reviews"}}
- "top authors with most issues?" → {{"tools": [{{"name": "execute_code_review_sql", "args": {{"query": "SELECT pr_author, SUM(count_critical + count_warning) as total_issues FROM pr_reviews GROUP BY pr_author ORDER BY total_issues DESC LIMIT 10"}}}}], "thought": "SQL for author stats"}}

CROSS-FEATURE QUERIES (combining code review + CV data):
- "Do we have the right skills to fix our technical debt?" → {{"tools": [{{"name": "analyze_skills_gap", "args": {{}}}}], "thought": "analyze skills vs technical debt"}}
- "Can our team handle the breaking changes?" → {{"tools": [{{"name": "execute_code_review_sql", "args": {{"query": "SELECT DISTINCT file_path, severity, recommendation FROM breaking_changes ORDER BY severity DESC LIMIT 20"}}}}, {{"name": "get_top_skills", "args": {{"limit": 20}}}}], "thought": "get breaking changes and team skills to compare"}}
- "Who can fix the critical issues in our codebase?" → {{"tools": [{{"name": "execute_code_review_sql", "args": {{"query": "SELECT file_path, entity_name, recommendation FROM breaking_changes WHERE severity = 'critical' LIMIT 10"}}}}, {{"name": "get_all_candidates", "args": {{"limit": 50}}}}], "thought": "get critical issues and candidates to match skills"}}
- "Skills needed vs skills we have" → {{"tools": [{{"name": "analyze_skills_gap", "args": {{}}}}], "thought": "comprehensive skills gap analysis"}}

IMPORTANT: Return ONLY the JSON object, no markdown, no explanation."""),
    ("human", "{query}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an HR assistant. Answer based ONLY on the data provided.

DATA:
{data}

Rules:
1. Use exact numbers from the data
2. Mention specific names when relevant  
3. If data is insufficient, say so
4. Be concise but helpful
5. For cross-feature questions (code review + CV), synthesize insights from both data sources
6. When analyzing skills gaps, clearly state: skills needed, skills available, and gaps
7. Provide actionable recommendations when appropriate"""),
    ("human", "{query}"),
])

VALIDATE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Check if this answer is accurate based on the data.

DATA: {data}
ANSWER: {answer}

Respond with JSON:
{{"valid": true/false, "action": "accept"|"retry_tools"|"retry_answer", "reason": "brief explanation"}}

- valid=true, action="accept": Answer matches data
- valid=false, action="retry_answer": Data is correct but answer has errors
- valid=false, action="retry_tools": Need different data"""),
    ("human", "Is this answer accurate?"),
])


# ═══════════════════════════════════════════════════════════════════════════════
# Nodes
# ═══════════════════════════════════════════════════════════════════════════════

async def plan_node(state: ChatState, tools: list[StructuredTool]) -> dict[str, Any]:
    """Plan which tools to call (ReAct: Thought → Action)."""
    llm = get_chat_model()
    
    tool_desc = "\n".join(f"- {t.name}: {t.description}" for t in tools)
    
    prompt = REACT_PROMPT.format(tool_descriptions=tool_desc, query=state["query"])
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    
    try:
        content = response.content.strip()
        
        # Try to extract JSON from various formats
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        # Remove any leading/trailing text before/after JSON
        if content.startswith("{"):
            # Find the matching closing brace
            brace_count = 0
            end_idx = 0
            for i, ch in enumerate(content):
                if ch == '{':
                    brace_count += 1
                elif ch == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i + 1
                        break
            content = content[:end_idx]
        
        parsed = json.loads(content)
        tool_calls = [{"name": t["name"], "args": t.get("args", {})} for t in parsed.get("tools", [])]
        
        if not tool_calls:
            raise ValueError("No tools found in response")
            
        logger.info(f"plan: {[t['name'] for t in tool_calls]}")
        return {"tool_calls": tool_calls}
        
    except Exception as e:
        logger.warning(f"plan parse error: {e}, response: {response.content[:200]}")
        # Fallback: infer from query
        query_lower = state["query"].lower()
        if "how many" in query_lower or "count" in query_lower:
            return {"tool_calls": [{"name": "get_candidate_count", "args": {}}]}
        elif "experience" in query_lower or "years" in query_lower:
            return {"tool_calls": [{"name": "get_experience_stats", "args": {}}]}
        else:
            return {"tool_calls": [{"name": "get_all_candidates", "args": {"limit": 20}}]}


async def execute_node(state: ChatState, tools: list[StructuredTool]) -> dict[str, Any]:
    """Execute planned tools (ReAct: Action → Observation)."""
    tool_map = {t.name: t for t in tools}
    results: list[ToolResult] = []
    sources: list[str] = []
    
    for tc in state.get("tool_calls", []):
        name, args = tc["name"], tc.get("args", {})
        tool = tool_map.get(name)
        
        if not tool:
            results.append(ToolResult(tool=name, error=f"Unknown: {name}"))
            continue
        
        try:
            data = await tool.ainvoke(args)
            results.append(ToolResult(tool=name, data=data))
            # Track data source
            if "semantic" in name:
                sources.append("Vector DB")
            elif "code_review" in name or "sql" in name:
                sources.append("Code Review DB")
            elif "skills_gap" in name:
                sources.append("Code Review DB")
                sources.append("Candidate DB")
            else:
                sources.append("Candidate DB")
            logger.info(f"execute: {name} ✓")
        except Exception as e:
            results.append(ToolResult(tool=name, error=str(e)))
            logger.error(f"execute: {name} ✗ {e}")
    
    return {"tool_results": results, "sources": list(set(sources))}


async def answer_node(state: ChatState) -> dict[str, Any]:
    """Generate answer from tool results."""
    llm = get_chat_model()
    
    # Format data
    data_parts = []
    for r in state.get("tool_results", []):
        if r.data:
            data_parts.append(f"[{r.tool}]: {json.dumps(r.data, indent=1)}")
        elif r.error:
            data_parts.append(f"[{r.tool}]: ERROR - {r.error}")
    
    data_str = "\n".join(data_parts) or "No data available."
    
    prompt = ANSWER_PROMPT.format(data=data_str, query=state["query"])
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    
    logger.info("answer: generated")
    return {"answer": response.content, "confidence": 0.8}


async def validate_node(state: ChatState) -> dict[str, Any]:
    """Validate answer against data (self-correction check)."""
    retries = state.get("retries", 0)
    max_retries = state.get("max_retries", 2)
    
    # Skip if max retries or high confidence
    if retries >= max_retries or state.get("confidence", 0) >= 0.95:
        return {"validation": Validation(valid=True), "done": True}
    
    llm = get_chat_model()
    
    data_str = "\n".join(
        f"[{r.tool}]: {json.dumps(r.data)}" 
        for r in state.get("tool_results", []) if r.data
    )
    
    prompt = VALIDATE_PROMPT.format(data=data_str, answer=state.get("answer", ""))
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    
    try:
        content = response.content
        if "```" in content:
            content = content.split("```")[1].replace("json", "").strip()
        parsed = json.loads(content)
        
        v = Validation(
            valid=parsed.get("valid", True),
            action=parsed.get("action", "accept"),
            reason=parsed.get("reason", "")
        )
    except:
        v = Validation(valid=True, action="accept")
    
    logger.info(f"validate: valid={v.valid}, action={v.action}")
    
    if v.valid or v.action == "accept":
        return {"validation": v, "done": True}
    
    return {"validation": v, "retries": retries + 1, "done": False}

