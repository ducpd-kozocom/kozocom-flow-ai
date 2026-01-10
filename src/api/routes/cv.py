# ============================================================
# src/api/routes/cv.py
# CV Analysis Endpoints - Upload & Semantic Search
# ============================================================

from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.api.deps import (
    CVExtractorDep,
    PDFExtractorDep,
    VectorServiceDep,
    CandidateRepo,
    JobRepo,
    CSVFilterDep,
)
from src.ai.pipeline import CVPipeline

router = APIRouter(prefix="/cv", tags=["CV Analysis"])


# ─────────────────────────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────────────────────────
class CVAnalyzeRequest(BaseModel):
    """Request for CV analysis."""
    raw_text: str = Field(..., min_length=10, description="CV text")


class CVAnalyzeResponse(BaseModel):
    """Response from CV analysis."""
    name: str
    email: str | None = None
    phone: str | None = None
    skills: list[str] = []
    years_experience: int | None = None
    current_role: str | None = None
    education: dict[str, Any] | None = None
    summary: str | None = None


class AskRequest(BaseModel):
    """Request for asking questions over CVs."""
    question: str = Field(..., min_length=3, description="Natural language question")
    top_k: int = Field(5, ge=1, le=20, description="Number of results")


class CandidateResult(BaseModel):
    """A candidate result from search."""
    id: int
    name: str
    score: float
    current_role: str | None = None
    skills: list[str] = []
    summary: str | None = None


class AskResponse(BaseModel):
    """Response from ask endpoint."""
    question: str
    candidates: list[CandidateResult]
    total: int


class UploadResult(BaseModel):
    """Result of a single file upload."""
    filename: str
    success: bool
    candidate_id: int | None = None
    error: str | None = None


class UploadResponse(BaseModel):
    """Response from upload endpoint."""
    uploaded: int
    failed: int
    results: list[UploadResult]


# ─────────────────────────────────────────────────────────────
# UPLOAD ENDPOINT
# ─────────────────────────────────────────────────────────────
@router.post("/upload", response_model=UploadResponse)
async def upload_cvs(
    files: list[UploadFile] = File(..., description="PDF files to upload"),
    pdf_extractor: PDFExtractorDep = None,
    cv_extractor: CVExtractorDep = None,
    vector_service: VectorServiceDep = None,
):
    """
    Upload multiple CV PDF files.
    
    Pipeline (parallel across files):
    1. Parse PDF → 2. Clean text → 3. Extract with LLM → 4. Save to DB → 5. Embed → 6. Store vector
    """
    from src.db.connection import async_session
    from src.db.repositories import CandidateRepository
    
    # Initialize pipeline with session factory (creates new session per document)
    pipeline = CVPipeline(
        pdf_extractor=pdf_extractor,
        llm_extractor=cv_extractor,
        embedder=vector_service.embedder,
        session_factory=async_session,
        repo_class=CandidateRepository,
        vector_client=vector_service.pinecone,
        max_concurrent=5
    )
    
    # Read file contents
    file_data = []
    for f in files:
        content = await f.read()
        file_data.append((f.filename or "unknown.pdf", content))
    
    # Process all CVs in parallel with semaphore control
    results = await pipeline.process_batch(file_data)
    
    # Convert to response format
    upload_results = [
        UploadResult(
            filename=r.filename,
            success=r.success,
            candidate_id=r.candidate_id if r.success else None,
            error=r.error
        )
        for r in results
    ]
    
    return UploadResponse(
        uploaded=sum(1 for r in results if r.success),
        failed=sum(1 for r in results if not r.success),
        results=upload_results,
    )


# ─────────────────────────────────────────────────────────────
# ASK ENDPOINT
# ─────────────────────────────────────────────────────────────
@router.post("/ask", response_model=AskResponse)
async def ask_question(
    request: AskRequest,
    vector_service: VectorServiceDep,
    repo: CandidateRepo,
):
    """
    Ask natural language questions over all uploaded CVs.
    
    Examples:
    - "Find candidates suitable for a backend developer position"
    - "Who has experience with Node.js and PostgreSQL?"
    - "Top 3 candidates with Python and AI experience"
    """
    try:
        matches = await vector_service.search_similar(
            query=request.question,
            top_k=request.top_k
        )
        
        candidates = []
        for match in matches:
            candidate_id = match.get("candidate_id")
            if candidate_id:
                candidate = await repo.get_by_id(int(candidate_id))
                if candidate:
                    candidates.append(CandidateResult(
                        id=candidate.id,
                        name=candidate.name,
                        score=round(match.get("score", 0), 4),
                        current_role=candidate.current_role,
                        skills=candidate.skills or [],
                        summary=candidate.summary,
                    ))
        
        return AskResponse(
            question=request.question,
            candidates=candidates,
            total=len(candidates),
        )
        
    except Exception as e:
        raise HTTPException(500, f"Search failed: {e}")


# ─────────────────────────────────────────────────────────────
# ANALYZE ENDPOINT (Text input)
# ─────────────────────────────────────────────────────────────
@router.post("/analyze", response_model=CVAnalyzeResponse)
async def analyze_cv(
    request: CVAnalyzeRequest,
    extractor: CVExtractorDep
):
    """Analyze CV text and extract structured data."""
    try:
        result = await extractor.extract(request.raw_text)
        return CVAnalyzeResponse(**result)
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {e}")


# ─────────────────────────────────────────────────────────────
# CANDIDATES ENDPOINTS
# ─────────────────────────────────────────────────────────────
@router.get("/candidates")
async def list_candidates(
    repo: CandidateRepo,
    skip: int = 0,
    limit: int = 20
):
    """List all candidates."""
    candidates = await repo.list_all(skip=skip, limit=limit)
    return {
        "candidates": [c.to_dict() for c in candidates],
        "total": len(candidates)
    }


@router.get("/candidates/{candidate_id}")
async def get_candidate(
    candidate_id: int,
    repo: CandidateRepo
):
    """Get candidate by ID."""
    candidate = await repo.get_by_id(candidate_id)
    if not candidate:
        raise HTTPException(404, "Candidate not found")
    return candidate.to_dict()


@router.delete("/candidates/{candidate_id}")
async def delete_candidate(
    candidate_id: int,
    repo: CandidateRepo,
    vector_service: VectorServiceDep,
):
    """Delete candidate and their vector."""
    candidate = await repo.get_by_id(candidate_id)
    if not candidate:
        raise HTTPException(404, "Candidate not found")
    
    await vector_service.delete_candidate(candidate_id)
    await repo.delete(candidate_id)
    
    return {"success": True, "deleted_id": candidate_id}


# ─────────────────────────────────────────────────────────────
# HR FILTER ENDPOINTS
# ─────────────────────────────────────────────────────────────
class FilterRequest(BaseModel):
    """Request for HR-style candidate filtering."""
    job_id: int = Field(..., description="Job description ID to filter against")
    min_score: float = Field(0.0, ge=0, le=100, description="Minimum score threshold")
    top_k: int = Field(20, ge=1, le=100, description="Maximum number of results")
    include_explanations: bool = Field(True, description="Include detailed explanations")


class FilteredCandidate(BaseModel):
    """A filtered candidate with HR score."""
    id: int
    name: str
    email: str | None = None
    current_role: str | None = None
    years_experience: int | None = None
    skills: list[str] = []
    final_score: float
    recommendation: str
    score_breakdown: dict[str, Any]
    explanation: dict[str, Any] | None = None


class FilterResponse(BaseModel):
    """Response from filter endpoint."""
    job_title: str
    total_candidates: int
    filtered_count: int
    min_score_applied: float
    candidates: list[FilteredCandidate]


@router.post("/filter", response_model=FilterResponse)
async def filter_candidates(
    request: FilterRequest,
    repo: CandidateRepo,
    job_repo: JobRepo,
    filter_service: CSVFilterDep,
):
    """
    Filter candidates against a job description with HR-style scoring.
    
    Applies weighted scoring based on:
    - Skill Match (40%): Coverage of required vs nice-to-have skills
    - Experience Relevance (30%): Years experience vs requirements
    - Role Similarity (20%): Semantic similarity to target role
    - Stability Signals (10%): Job tenure and career patterns
    
    Also detects red flags:
    - Short job durations (<6 months): -5 penalty
    - Skill mismatch: -10 penalty
    - Overqualification: -8 penalty
    - Frequent job changes: -5 penalty
    """
    # Get job description
    job = await job_repo.get_by_id(request.job_id)
    if not job:
        raise HTTPException(404, "Job description not found")
    
    job_requirements = job.to_requirements()
    
    # Get all candidates
    candidates = await repo.list_all(limit=1000)
    if not candidates:
        return FilterResponse(
            job_title=job.title,
            total_candidates=0,
            filtered_count=0,
            min_score_applied=request.min_score,
            candidates=[],
        )
    
    # Convert to dicts
    candidate_dicts = [c.to_dict() for c in candidates]
    
    # Filter and score
    results = await filter_service.filter_candidates(
        candidates=candidate_dicts,
        job_requirements=job_requirements,
        min_score=request.min_score,
        include_explanations=request.include_explanations,
    )
    
    # Limit results
    results = results[:request.top_k]
    
    # Build response
    filtered_candidates = []
    for r in results:
        candidate = r["candidate"]
        breakdown = r["score_breakdown"]
        explanation = r.get("explanation")
        
        from src.ai.services.explanation_generator import ExplanationGenerator
        recommendation = ExplanationGenerator.generate_recommendation(breakdown.final_score)
        
        filtered_candidates.append(FilteredCandidate(
            id=candidate.get("id"),
            name=candidate.get("name", "Unknown"),
            email=candidate.get("email"),
            current_role=candidate.get("current_role"),
            years_experience=candidate.get("years_experience"),
            skills=candidate.get("skills", []),
            final_score=round(breakdown.final_score, 1),
            recommendation=recommendation,
            score_breakdown=breakdown.to_dict(),
            explanation=explanation,
        ))
    
    return FilterResponse(
        job_title=job.title,
        total_candidates=len(candidates),
        filtered_count=len(filtered_candidates),
        min_score_applied=request.min_score,
        candidates=filtered_candidates,
    )


from fastapi.responses import StreamingResponse


@router.get("/filter/csv")
async def export_filtered_csv(
    job_id: int,
    repo: CandidateRepo,
    job_repo: JobRepo,
    filter_service: CSVFilterDep,
    min_score: float = 0.0,
):
    """
    Export filtered candidates as CSV with HR scores.
    
    Returns a downloadable CSV file with:
    - Candidate information
    - Score breakdown by category
    - Red flags and penalties
    - Recommendation status
    """
    # Get job description
    job = await job_repo.get_by_id(job_id)
    if not job:
        raise HTTPException(404, "Job description not found")
    
    job_requirements = job.to_requirements()
    
    # Get all candidates
    candidates = await repo.list_all(limit=1000)
    if not candidates:
        raise HTTPException(404, "No candidates found")
    
    # Convert to dicts
    candidate_dicts = [c.to_dict() for c in candidates]
    
    # Filter and score
    results = await filter_service.filter_candidates(
        candidates=candidate_dicts,
        job_requirements=job_requirements,
        min_score=min_score,
        include_explanations=False,
    )
    
    # Generate CSV
    csv_content = filter_service.generate_csv(results, job.title)
    
    # Return as downloadable file
    filename = f"candidates_{job.title.replace(' ', '_').lower()}.csv"
    
    return StreamingResponse(
        iter([csv_content]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

