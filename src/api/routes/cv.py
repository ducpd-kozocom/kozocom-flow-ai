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

