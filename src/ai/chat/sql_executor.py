# ============================================================
# src/ai/chat/sql_executor.py
# Safe SQL Query Executor for Code Review Database
# ============================================================
"""
Execute read-only SQL queries against the code review database.
Includes query validation and result limiting for safety.
"""

import asyncio
import logging
import re
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from src.core.config import get_settings

logger = logging.getLogger(__name__)

# Dangerous SQL patterns to block
BLOCKED_PATTERNS = [
    r"\bDROP\b",
    r"\bDELETE\b",
    r"\bTRUNCATE\b",
    r"\bINSERT\b",
    r"\bUPDATE\b",
    r"\bALTER\b",
    r"\bCREATE\b",
    r"\bGRANT\b",
    r"\bREVOKE\b",
    r"\bEXECUTE\b",
    r"\bEXEC\b",
    r"--",  # SQL comments (potential injection)
    r";.*;",  # Multiple statements
]

# Maximum rows to return
MAX_ROWS = 100

# Query timeout in seconds
QUERY_TIMEOUT = 10


def validate_query(query: str) -> tuple[bool, str]:
    """
    Validate SQL query is safe to execute.
    Returns (is_valid, error_message).
    """
    query_upper = query.upper().strip()
    
    # Must be a SELECT statement
    if not query_upper.startswith("SELECT"):
        return False, "Only SELECT queries are allowed"
    
    # Check for blocked patterns
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, query_upper):
            return False, f"Query contains blocked pattern: {pattern}"
    
    return True, ""


async def execute_sql_query(query: str) -> dict[str, Any]:
    """
    Execute a read-only SQL query against the code review database.
    
    Args:
        query: SQL SELECT query to execute
        
    Returns:
        Dictionary with 'columns', 'rows', and 'row_count' keys,
        or 'error' key if query fails.
    """
    settings = get_settings()
    
    if not settings.DATABASE_URL:
        return {"error": "Database not configured (DATABASE_URL)"}
    
    # Validate query
    is_valid, error = validate_query(query)
    if not is_valid:
        return {"error": error}
    
    # Ensure async URL format
    db_url = settings.DATABASE_URL
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+asyncpg://")
    
    # Remove unsupported params for asyncpg
    if "?" in db_url:
        from urllib.parse import parse_qs, urlencode, urlparse, urlunparse
        parsed = urlparse(db_url)
        query_params = parse_qs(parsed.query)
        for param in ["sslmode", "channel_binding", "connect_timeout"]:
            query_params.pop(param, None)
        new_query = urlencode(query_params, doseq=True)
        db_url = urlunparse(parsed._replace(query=new_query))
    
    try:
        # Create engine with connection pooling disabled (one-off query)
        engine = create_async_engine(db_url, pool_pre_ping=True)
        
        async with engine.connect() as conn:
            # Add LIMIT if not present
            query_with_limit = query
            if "LIMIT" not in query.upper():
                query_with_limit = f"{query.rstrip(';')} LIMIT {MAX_ROWS}"
            
            # Execute with timeout
            result = await asyncio.wait_for(
                conn.execute(text(query_with_limit)),
                timeout=QUERY_TIMEOUT
            )
            
            rows = result.fetchall()
            columns = list(result.keys())
            
            # Convert to list of dicts
            data = [dict(zip(columns, row)) for row in rows]
            
            logger.info(f"SQL query executed: {len(data)} rows returned")
            
            return {
                "columns": columns,
                "rows": data,
                "row_count": len(data),
            }
            
    except asyncio.TimeoutError:
        return {"error": f"Query timed out after {QUERY_TIMEOUT} seconds"}
    except Exception as e:
        logger.error(f"SQL query error: {e}")
        return {"error": str(e)}
    finally:
        await engine.dispose()


# Database schema for LLM context
CODE_REVIEW_SCHEMA = """
-- Code Review Database Schema --

TABLE: repositories
  - id (int, primary key)
  - owner (varchar) - GitHub org/user, e.g. "kozocom"
  - name (varchar) - Repo name, e.g. "flow-backend"  
  - is_active (boolean)
  - last_review_at (timestamp)

TABLE: pr_reviews
  - id (int, primary key)
  - repository_id (int, foreign key -> repositories.id)
  - pr_number (int)
  - pr_title (varchar)
  - pr_author (varchar) - GitHub username
  - status (varchar) - 'pending', 'completed', 'skipped'
  - total_files (int)
  - total_changes (int)
  - count_critical (int) - critical issues found
  - count_warning (int) - warnings found
  - created_at (timestamp)

TABLE: breaking_changes
  - id (int, primary key)
  - review_id (int, foreign key -> pr_reviews.id)
  - file_path (varchar)
  - entity_name (varchar) - function/class name
  - change_type (varchar) - type of breaking change
  - severity (varchar) - 'critical' or 'warning'
  - recommendation (text)

TABLE: review_comments
  - id (int, primary key)
  - review_id (int, foreign key -> pr_reviews.id)
  - file_path (varchar)
  - severity (varchar)
  - message (text)
"""
