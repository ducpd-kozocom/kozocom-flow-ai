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
    CandidateRepo,  # Still used in other endpoints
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
