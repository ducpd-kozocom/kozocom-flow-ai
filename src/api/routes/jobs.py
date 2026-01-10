# ============================================================
# src/api/routes/jobs.py
# Job Description Endpoints
# ============================================================

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.api.deps import JobRepo


router = APIRouter(prefix="/jobs", tags=["Job Descriptions"])


# ─────────────────────────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────────────────────────
class JobCreateRequest(BaseModel):
    """Request for creating a job description."""
    title: str = Field(..., min_length=2, description="Job title")
    description: str | None = Field(None, description="Job description")
    department: str | None = Field(None, description="Department")
    required_skills: list[str] = Field(default=[], description="Required skills")
    nice_to_have_skills: list[str] = Field(default=[], description="Nice-to-have skills")
    min_years_experience: int | None = Field(None, ge=0, description="Minimum years")
    max_years_experience: int | None = Field(None, ge=0, description="Maximum years")
    location: str | None = Field(None, description="Location")
    remote_allowed: bool = Field(False, description="Remote work allowed")


class JobResponse(BaseModel):
    """Job description response."""
    id: int
    title: str
    description: str | None = None
    department: str | None = None
    required_skills: list[str] = []
    nice_to_have_skills: list[str] = []
    min_years_experience: int | None = None
    max_years_experience: int | None = None
    location: str | None = None
    remote_allowed: bool = False
    is_active: bool = True
    created_at: str | None = None


# ─────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────
@router.post("", response_model=JobResponse)
async def create_job(
    request: JobCreateRequest,
    repo: JobRepo
):
    """Create a new job description."""
    try:
        job = await repo.create(request.model_dump())
        return JobResponse(**job.to_dict())
    except Exception as e:
        raise HTTPException(500, f"Failed to create job: {e}")


@router.get("", response_model=list[JobResponse])
async def list_jobs(
    repo: JobRepo,
    skip: int = 0,
    limit: int = 20,
    active_only: bool = True
):
    """List job descriptions."""
    if active_only:
        jobs = await repo.list_active(skip=skip, limit=limit)
    else:
        jobs = await repo.list_all(skip=skip, limit=limit)
    return [JobResponse(**job.to_dict()) for job in jobs]


@router.get("/{job_id}", response_model=JobResponse)
async def get_job(
    job_id: int,
    repo: JobRepo
):
    """Get job description by ID."""
    job = await repo.get_by_id(job_id)
    if not job:
        raise HTTPException(404, "Job description not found")
    return JobResponse(**job.to_dict())


@router.put("/{job_id}", response_model=JobResponse)
async def update_job(
    job_id: int,
    request: JobCreateRequest,
    repo: JobRepo
):
    """Update job description."""
    job = await repo.update(job_id, request.model_dump())
    if not job:
        raise HTTPException(404, "Job description not found")
    return JobResponse(**job.to_dict())


@router.delete("/{job_id}")
async def delete_job(
    job_id: int,
    repo: JobRepo
):
    """Delete job description."""
    job = await repo.get_by_id(job_id)
    if not job:
        raise HTTPException(404, "Job description not found")
    await repo.delete(job_id)
    return {"success": True, "deleted_id": job_id}
