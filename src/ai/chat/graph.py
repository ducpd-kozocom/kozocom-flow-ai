# src/ai/chat/graph.py
"""LangGraph Workflow for Chat Agent with ReAct pattern."""

import logging
from typing import Literal

from langgraph.graph import END, StateGraph

from .state import ChatState
from .tools import create_tools
from .nodes import plan_node, execute_node, answer_node, validate_node

logger = logging.getLogger(__name__)


def route_after_validate(state: ChatState) -> Literal["plan", "answer", "end"]:
    """Route based on validation result."""
    if state.get("done"):
        return "end"
    
    v = state.get("validation")
    if v and v.action == "retry_tools":
        return "plan"
    if v and v.action == "retry_answer":
        return "answer"
    return "end"


def create_graph(tools):
    """Create chat agent graph.
    
    Flow: plan → execute → answer → validate → (retry or end)
    """
    graph = StateGraph(ChatState)
    
    # Bind tools to nodes (need wrapper for async)
    async def plan_wrapper(s): return await plan_node(s, tools)
    async def execute_wrapper(s): return await execute_node(s, tools)
    
    graph.add_node("plan", plan_wrapper)
    graph.add_node("execute", execute_wrapper)
    graph.add_node("answer", answer_node)
    graph.add_node("validate", validate_node)
    
    # Edges
    graph.set_entry_point("plan")
    graph.add_edge("plan", "execute")
    graph.add_edge("execute", "answer")
    graph.add_edge("answer", "validate")
    graph.add_conditional_edges("validate", route_after_validate, 
                                {"plan": "plan", "answer": "answer", "end": END})
    
    return graph.compile()


async def run_chat(
    message: str,
    candidate_repo,
    job_repo,
    vector_service,
    conversation_id: str | None = None,
    max_retries: int = 2,
) -> dict:
    """Run chat agent.
    
    Returns: {message, data, sources, validation}
    """
    tools = create_tools(candidate_repo, job_repo, vector_service)
    app = create_graph(tools)
    
    state: ChatState = {
        "query": message,
        "tool_calls": [],
        "tool_results": [],
        "answer": None,
        "confidence": 0.0,
        "sources": [],
        "validation": None,
        "retries": 0,
        "max_retries": max_retries,
        "done": False,
    }
    
    try:
        final = await app.ainvoke(state)
        
        return {
            "message": final.get("answer", ""),
            "data": {"results": [{"tool": r.tool, "data": r.data} for r in final.get("tool_results", []) if r.data]},
            "sources": final.get("sources", []),
            "validation": {
                "valid": final.get("validation").valid if final.get("validation") else None,
                "retries": final.get("retries", 0),
            } if final.get("validation") else None,
        }
    except Exception as e:
        logger.error(f"chat error: {e}", exc_info=True)
        return {"message": f"Error: {e}", "data": None, "sources": [], "error": str(e)}

