# ============================================================
# tests/conftest.py
# Pytest Configuration - Fix Python path and async event loop
# ============================================================

import sys
from pathlib import Path

import pytest
import asyncio

# Add project root to Python path so 'src' module can be imported
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


# ═══════════════════════════════════════════════════════════════════════════════
# Fix Windows async event loop issues with httpx/Ollama
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="function", autouse=True)
def reset_llm_cache():
    """Reset the LLM cache before each test to avoid stale connections."""
    # Clear the cached LLM model before test
    from src.ai.llm import gemini
    gemini._chat_model = None
    
    yield
    
    # Clear again after test
    gemini._chat_model = None


@pytest.fixture(scope="session")
def event_loop_policy():
    """Use WindowsSelectorEventLoopPolicy on Windows to avoid ProactorEventLoop issues."""
    import platform
    
    if platform.system() == "Windows":
        # SelectorEventLoop works better with httpx on Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    return asyncio.get_event_loop_policy()


@pytest.fixture(scope="function")
def event_loop(event_loop_policy):
    """Create a new event loop for each test function."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    yield loop
    
    # Properly close pending tasks
    try:
        # Cancel pending tasks
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        
        # Wait for cancellation
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        
        loop.run_until_complete(loop.shutdown_asyncgens())
    except Exception:
        pass
    finally:
        asyncio.set_event_loop(None)
        loop.close()
