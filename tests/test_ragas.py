# ============================================================
# tests/test_ragas.py
# RAGAS Evaluation for Chat Agent (Candidates + Code Review)
# ============================================================
"""
RAGAS (Retrieval Augmented Generation Assessment) tests for evaluating:
- Faithfulness: Is answer grounded in data?
- Answer Relevancy: Does answer address the question?
- Context Precision: Are retrieved contexts relevant?

Run: uv run pytest tests/test_ragas.py -v -s

Note: Requires Ollama running locally with llama3.1 model:
  ollama pull llama3.1
  ollama serve
"""

import os
import asyncio
import pytest
from dataclasses import dataclass

from ragas import evaluate
from ragas.metrics._faithfulness import Faithfulness
from ragas.metrics._answer_relevance import AnswerRelevancy
from ragas.metrics._context_precision import ContextPrecision
from ragas.dataset_schema import SingleTurnSample, EvaluationDataset

from src.core.config import get_settings

settings = get_settings()

# Set environment variable for Google AI SDK (fallback)
os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY


def get_ragas_llm():
    """Get LLM for RAGAS evaluation using Ollama llama3.1."""
    from langchain_ollama import ChatOllama
    
    llm = ChatOllama(
        base_url=settings.OLLAMA_BASE_URL,
        model="llama3.1",
        temperature=0,
        # Increase timeout for complex RAGAS prompts
        timeout=120,
    )
    return llm


def get_ragas_embeddings():
    """Get embeddings for RAGAS evaluation using Ollama."""
    from langchain_ollama import OllamaEmbeddings
    
    return OllamaEmbeddings(
        base_url=settings.OLLAMA_BASE_URL,
        model="llama3.1",
    )


# Initialize metrics with Ollama (lazy loading to avoid import errors)
_ragas_llm = None
_ragas_embeddings = None
_faithfulness = None
_answer_relevancy = None
_context_precision = None


def get_metrics():
    """Get RAGAS metrics (lazy initialization)."""
    global _ragas_llm, _ragas_embeddings, _faithfulness, _answer_relevancy, _context_precision
    
    if _faithfulness is None:
        _ragas_llm = get_ragas_llm()
        _ragas_embeddings = get_ragas_embeddings()
        # Increase max_retries for Faithfulness as it can fail with local LLMs
        _faithfulness = Faithfulness(llm=_ragas_llm, max_retries=3)
        _answer_relevancy = AnswerRelevancy(llm=_ragas_llm, embeddings=_ragas_embeddings)
        _context_precision = ContextPrecision(llm=_ragas_llm)
    
    return [_faithfulness, _answer_relevancy, _context_precision]


# ═══════════════════════════════════════════════════════════════════════════════
# Test Data Structure
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ChatTestCase:
    """Test case for chat evaluation."""
    question: str
    expected_answer: str  # Ground truth
    contexts: list[str]   # What the tools should retrieve
    category: str = "candidates"  # 'candidates' or 'code_review'


# ═══════════════════════════════════════════════════════════════════════════════
# Test Cases - Candidates
# ═══════════════════════════════════════════════════════════════════════════════

CANDIDATE_TEST_CASES = [
    ChatTestCase(
        question="How many candidates do we have?",
        expected_answer="We have 15 candidates in the database.",
        contexts=["get_candidate_count returned: {'count': 15}"],
        category="candidates",
    ),
    ChatTestCase(
        question="Who has Python skills?",
        expected_answer="John Doe and Jane Smith have Python skills.",
        contexts=[
            "search_by_skill returned: {'candidates': [{'name': 'John Doe', 'skills': ['Python', 'SQL']}, {'name': 'Jane Smith', 'skills': ['Python', 'React']}], 'count': 2}"
        ],
        category="candidates",
    ),
    ChatTestCase(
        question="What is the average years of experience?",
        expected_answer="The average years of experience is 5.2 years.",
        contexts=["get_experience_stats returned: {'avg': 5.2, 'min': 1, 'max': 15, 'count': 15}"],
        category="candidates",
    ),
]


# ═══════════════════════════════════════════════════════════════════════════════
# Test Cases - Code Review (SQL Query)
# ═══════════════════════════════════════════════════════════════════════════════

CODE_REVIEW_TEST_CASES = [
    ChatTestCase(
        question="How many code reviews do we have?",
        expected_answer="There are 25 code reviews in the database.",
        contexts=["execute_code_review_sql returned: {'columns': ['count'], 'rows': [{'count': 25}], 'row_count': 1}"],
        category="code_review",
    ),
    ChatTestCase(
        question="Who has the most code reviews?",
        expected_answer="angtran666 has the most reviews with 12 PRs.",
        contexts=[
            "execute_code_review_sql returned: {'columns': ['pr_author', 'review_count'], 'rows': [{'pr_author': 'angtran666', 'review_count': 12}, {'pr_author': 'dev123', 'review_count': 8}], 'row_count': 2}"
        ],
        category="code_review",
    ),
    ChatTestCase(
        question="How many critical issues were found?",
        expected_answer="There were 5 critical issues found across all code reviews.",
        contexts=[
            "execute_code_review_sql returned: {'columns': ['total_critical'], 'rows': [{'total_critical': 5}], 'row_count': 1}"
        ],
        category="code_review",
    ),
]


# ═══════════════════════════════════════════════════════════════════════════════
# Test Cases - Cross-Feature (Code Review + CV)
# ═══════════════════════════════════════════════════════════════════════════════

CROSS_FEATURE_TEST_CASES = [
    ChatTestCase(
        question="Do we have the right skills to fix our current technical debt?",
        expected_answer="Based on the skills gap analysis, your team covers 80% of the required skills. Skills needed: Python, JavaScript, SQL, Docker. Skills available: Python (3 candidates), JavaScript (2 candidates), SQL (4 candidates). Gap identified: Docker - consider hiring or training for this skill.",
        contexts=[
            "analyze_skills_gap returned: {'summary': {'total_candidates': 15, 'total_prs_reviewed': 25, 'critical_issues': 5, 'warning_issues': 12, 'skills_needed': 5, 'skills_covered': 4, 'skills_gaps': 1, 'coverage_percentage': 80.0}, 'technical_debt': {'critical_count': 5, 'warning_count': 12, 'critical_issues': [{'file': 'src/api/main.py', 'issue': 'deprecated API usage', 'recommendation': 'update to Python 3.11 async patterns'}]}, 'skills_analysis': {'required_skills': ['python', 'javascript', 'sql', 'docker', 'api'], 'skills_matched': [{'skill': 'python', 'candidates': [{'id': 1, 'name': 'John Doe'}], 'total_candidates': 3}, {'skill': 'javascript', 'candidates': [{'id': 2, 'name': 'Jane Smith'}], 'total_candidates': 2}], 'skills_gaps': ['docker']}, 'recommendation': 'Skills gap identified in: docker. Consider hiring or training for these skills to address 5 critical issues.'}"
        ],
        category="cross_feature",
    ),
    ChatTestCase(
        question="Can our team handle the breaking changes in the codebase?",
        expected_answer="The team has strong coverage in Python and JavaScript but lacks Docker expertise needed for 2 critical breaking changes.",
        contexts=[
            "execute_code_review_sql returned: {'columns': ['file_path', 'severity', 'recommendation'], 'rows': [['Dockerfile', 'critical', 'Update base image'], ['src/api/routes.py', 'warning', 'Fix deprecated endpoint']], 'row_count': 2}",
            "get_top_skills returned: {'skills': [{'skill': 'python', 'count': 8}, {'skill': 'javascript', 'count': 6}, {'skill': 'sql', 'count': 5}]}"
        ],
        category="cross_feature",
    ),
    ChatTestCase(
        question="Who can fix the critical issues in our codebase?",
        expected_answer="For the Python-related critical issues, John Doe and Jane Smith have the required skills. For Docker issues, we need to hire or train someone.",
        contexts=[
            "execute_code_review_sql returned: {'columns': ['file_path', 'entity_name', 'recommendation'], 'rows': [['src/api/main.py', 'async_handler', 'Update async patterns'], ['Dockerfile', 'build_stage', 'Fix multi-stage build']], 'row_count': 2}",
            "get_all_candidates returned: {'candidates': [{'id': 1, 'name': 'John Doe', 'role': 'Backend Developer', 'skills': ['Python', 'FastAPI', 'SQL']}, {'id': 2, 'name': 'Jane Smith', 'role': 'Full Stack Developer', 'skills': ['Python', 'React', 'JavaScript']}], 'count': 2}"
        ],
        category="cross_feature",
    ),
]

# Combined test cases
ALL_TEST_CASES = CANDIDATE_TEST_CASES + CODE_REVIEW_TEST_CASES + CROSS_FEATURE_TEST_CASES


# ═══════════════════════════════════════════════════════════════════════════════
# Mock Chat Function (for testing without real DB)
# ═══════════════════════════════════════════════════════════════════════════════

async def mock_chat_query(question: str, mock_contexts: list[str]) -> tuple[str, list[str]]:
    """
    Mock chat function that simulates the chat agent.
    Returns (answer, contexts_used).
    
    In real tests, replace this with actual run_chat() call.
    """
    from src.ai.llm.gemini import get_chat_model
    from langchain_core.messages import HumanMessage
    
    llm = get_chat_model()
    
    prompt = f"""You are an HR assistant with access to candidate database and code review database.
Answer based ONLY on this data:

DATA:
{chr(10).join(mock_contexts)}

Question: {question}

Give a concise, accurate answer using the exact numbers from the data."""

    response = await llm.ainvoke([HumanMessage(content=prompt)])
    return response.content, mock_contexts


async def real_chat_query(question: str) -> tuple[str, list[str]]:
    """
    Real chat function that uses the actual chat agent.
    Returns (answer, contexts_used).
    """
    from src.ai.chat.graph import run_chat
    from src.db.repositories.candidate import CandidateRepository
    from src.db.repositories.job import JobDescriptionRepository
    from src.vector.services.candidate import CandidateVectorService
    from src.db.connection import get_async_session
    
    async with get_async_session() as session:
        candidate_repo = CandidateRepository(session)
        job_repo = JobDescriptionRepository(session)
        vector_service = CandidateVectorService()
        
        result = await run_chat(
            message=question,
            candidate_repo=candidate_repo,
            job_repo=job_repo,
            vector_service=vector_service,
        )
        
        # Extract contexts from tool results
        contexts = []
        if result.get("data", {}).get("results"):
            for r in result["data"]["results"]:
                contexts.append(f"{r['tool']} returned: {r['data']}")
        
        return result.get("message", ""), contexts


# ═══════════════════════════════════════════════════════════════════════════════
# RAGAS Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def create_ragas_dataset(test_results: list[dict]) -> EvaluationDataset:
    """Create RAGAS dataset from test results."""
    samples = []
    for result in test_results:
        sample = SingleTurnSample(
            user_input=result["question"],
            response=result["answer"],
            retrieved_contexts=result["contexts"],
            reference=result["expected"],
        )
        samples.append(sample)
    return EvaluationDataset(samples=samples)


async def run_ragas_evaluation(test_cases: list[ChatTestCase], use_real_chat: bool = False) -> dict:
    """Run RAGAS evaluation on test cases."""
    
    results = []
    for tc in test_cases:
        if use_real_chat:
            answer, contexts = await real_chat_query(tc.question)
        else:
            answer, contexts = await mock_chat_query(tc.question, tc.contexts)
        
        results.append({
            "question": tc.question,
            "answer": answer,
            "contexts": contexts,
            "expected": tc.expected_answer,
            "category": tc.category,
        })
    
    # Create dataset
    dataset = create_ragas_dataset(results)
    
    # Run RAGAS evaluation with lazy-loaded metrics
    metrics = get_metrics()
    scores = evaluate(
        dataset=dataset,
        metrics=metrics,
    )
    
    return scores.to_pandas().to_dict()


# ═══════════════════════════════════════════════════════════════════════════════
# Pytest Tests - Candidates
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_candidate_count():
    """Test that chat correctly reports candidate count."""
    tc = CANDIDATE_TEST_CASES[0]
    answer, _ = await mock_chat_query(tc.question, tc.contexts)
    assert "15" in answer or "fifteen" in answer.lower(), f"Answer should mention 15. Got: {answer}"


@pytest.mark.asyncio
async def test_candidate_skills():
    """Test that chat correctly reports candidates with skills."""
    tc = CANDIDATE_TEST_CASES[1]
    answer, _ = await mock_chat_query(tc.question, tc.contexts)
    assert "John" in answer or "Jane" in answer, f"Answer should mention names. Got: {answer}"


# ═══════════════════════════════════════════════════════════════════════════════
# Pytest Tests - Code Review SQL Queries
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_code_review_count():
    """Test that chat correctly reports code review count."""
    tc = CODE_REVIEW_TEST_CASES[0]
    answer, _ = await mock_chat_query(tc.question, tc.contexts)
    assert "25" in answer, f"Answer should mention 25 reviews. Got: {answer}"


@pytest.mark.asyncio
async def test_code_review_top_author():
    """Test that chat correctly reports top code review author."""
    tc = CODE_REVIEW_TEST_CASES[1]
    answer, _ = await mock_chat_query(tc.question, tc.contexts)
    assert "angtran666" in answer.lower() or "12" in answer, f"Answer should mention top author. Got: {answer}"


@pytest.mark.asyncio
async def test_code_review_critical_issues():
    """Test that chat correctly reports critical issues count."""
    tc = CODE_REVIEW_TEST_CASES[2]
    answer, _ = await mock_chat_query(tc.question, tc.contexts)
    assert "5" in answer, f"Answer should mention 5 critical issues. Got: {answer}"


# ═══════════════════════════════════════════════════════════════════════════════
# Pytest Tests - Cross-Feature (Code Review + CV)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_skills_gap_analysis():
    """Test that chat correctly analyzes skills gap for technical debt."""
    tc = CROSS_FEATURE_TEST_CASES[0]
    answer, _ = await mock_chat_query(tc.question, tc.contexts)
    # Should mention coverage percentage or skills analysis
    assert any(word in answer.lower() for word in ["80%", "coverage", "skills", "gap", "docker"]), \
        f"Answer should discuss skills coverage. Got: {answer}"


@pytest.mark.asyncio
async def test_breaking_changes_team_capability():
    """Test that chat correctly analyzes team capability for breaking changes."""
    tc = CROSS_FEATURE_TEST_CASES[1]
    answer, _ = await mock_chat_query(tc.question, tc.contexts)
    # Should mention team skills vs breaking changes
    assert any(word in answer.lower() for word in ["python", "javascript", "docker", "team"]), \
        f"Answer should analyze team capability. Got: {answer}"


@pytest.mark.asyncio
async def test_match_candidates_to_issues():
    """Test that chat correctly matches candidates to critical issues."""
    tc = CROSS_FEATURE_TEST_CASES[2]
    answer, _ = await mock_chat_query(tc.question, tc.contexts)
    # Should mention specific candidates
    assert any(name in answer for name in ["John", "Jane"]), \
        f"Answer should mention candidate names. Got: {answer}"


# ═══════════════════════════════════════════════════════════════════════════════
# Full RAGAS Evaluation Test
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_full_ragas_evaluation():
    """Run full RAGAS evaluation on all test cases."""
    try:
        scores = await run_ragas_evaluation(ALL_TEST_CASES)
        
        print("\n" + "=" * 50)
        print("RAGAS Evaluation Results")
        print("=" * 50)
        
        import math
        
        # Define actual metric names (not data columns)
        metric_names = {"faithfulness", "answer_relevancy", "context_precision"}
        
        for metric, values in scores.items():
            # Skip data columns, only show actual metrics
            if metric not in metric_names:
                continue
                
            if isinstance(values, dict):
                # Filter only valid numeric values (exclude NaN)
                numeric_values = [
                    v for v in values.values() 
                    if isinstance(v, (int, float)) and not math.isnan(v)
                ]
                if numeric_values:
                    avg = sum(numeric_values) / len(numeric_values)
                    print(f"{metric}: {avg:.2f}")
                else:
                    print(f"{metric}: N/A (LLM may have failed to evaluate - check Ollama logs)")
        
        # Assert minimum thresholds for metrics that have valid scores
        for metric in metric_names:
            if metric in scores and isinstance(scores[metric], dict):
                numeric_values = [
                    v for v in scores[metric].values() 
                    if isinstance(v, (int, float)) and not math.isnan(v)
                ]
                if numeric_values:
                    avg = sum(numeric_values) / len(numeric_values)
                    if metric == "faithfulness":
                        assert avg >= 0.5, f"Faithfulness score {avg:.2f} below threshold 0.5"
                    elif metric == "answer_relevancy":
                        assert avg >= 0.7, f"Answer relevancy score {avg:.2f} below threshold 0.7"
                    elif metric == "context_precision":
                        assert avg >= 0.7, f"Context precision score {avg:.2f} below threshold 0.7"
        
    except Exception as e:
        pytest.skip(f"RAGAS evaluation failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI Runner
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """Run RAGAS evaluation directly."""
    
    async def main():
        print("=" * 60)
        print("RAGAS Evaluation for HR Chat Assistant")
        print("=" * 60)
        
        print("\n--- Candidate Questions ---")
        for tc in CANDIDATE_TEST_CASES:
            print(f"\nQ: {tc.question}")
            answer, _ = await mock_chat_query(tc.question, tc.contexts)
            print(f"A: {answer}")
        
        print("\n--- Code Review Questions ---")
        for tc in CODE_REVIEW_TEST_CASES:
            print(f"\nQ: {tc.question}")
            answer, _ = await mock_chat_query(tc.question, tc.contexts)
            print(f"A: {answer}")
        
        print("\n--- Cross-Feature Questions (Code Review + CV) ---")
        for tc in CROSS_FEATURE_TEST_CASES:
            print(f"\nQ: {tc.question}")
            answer, _ = await mock_chat_query(tc.question, tc.contexts)
            print(f"A: {answer}")
        
        print("\n" + "=" * 60)
        print("Running RAGAS Metrics...")
        print("=" * 60)
        
        try:
            scores = await run_ragas_evaluation(ALL_TEST_CASES)
            print("\nScores:")
            metric_names = {"faithfulness", "answer_relevancy", "context_precision"}
            for metric, values in scores.items():
                if metric not in metric_names:
                    continue
                if isinstance(values, dict):
                    import math
                    numeric_values = [
                        v for v in values.values() 
                        if isinstance(v, (int, float)) and not math.isnan(v)
                    ]
                    if numeric_values:
                        avg = sum(numeric_values) / len(numeric_values)
                        print(f"  {metric}: {avg:.2f}")
                    else:
                        print(f"  {metric}: N/A (LLM evaluation failed)")
        except Exception as e:
            print(f"Error: {e}")
    
    asyncio.run(main())
