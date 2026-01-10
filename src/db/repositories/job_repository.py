# ============================================================
# src/db/repositories/job_repository.py
# Job Description Repository
# ============================================================

from typing import Any

from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models.job_description import JobDescription


class JobRepository:
    """Repository for JobDescription CRUD operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, data: dict[str, Any]) -> JobDescription:
        """Create new job description."""
        job = JobDescription(**data)
        self.session.add(job)
        await self.session.flush()
        await self.session.refresh(job)
        return job

    async def get_by_id(self, job_id: int) -> JobDescription | None:
        """Get job description by ID."""
        result = await self.session.execute(
            select(JobDescription).where(JobDescription.id == job_id)
        )
        return result.scalar_one_or_none()

    async def list_active(self, skip: int = 0, limit: int = 100) -> list[JobDescription]:
        """List all active job descriptions."""
        result = await self.session.execute(
            select(JobDescription)
            .where(JobDescription.is_active == True)
            .order_by(JobDescription.created_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def list_all(self, skip: int = 0, limit: int = 100) -> list[JobDescription]:
        """List all job descriptions."""
        result = await self.session.execute(
            select(JobDescription)
            .order_by(JobDescription.created_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def update(self, job_id: int, data: dict[str, Any]) -> JobDescription | None:
        """Update job description."""
        job = await self.get_by_id(job_id)
        if job:
            for key, value in data.items():
                setattr(job, key, value)
            await self.session.flush()
        return job

    async def delete(self, job_id: int) -> bool:
        """Delete job description."""
        result = await self.session.execute(
            delete(JobDescription).where(JobDescription.id == job_id)
        )
        return result.rowcount > 0

    async def deactivate(self, job_id: int) -> JobDescription | None:
        """Soft delete by deactivating."""
        return await self.update(job_id, {"is_active": False})
