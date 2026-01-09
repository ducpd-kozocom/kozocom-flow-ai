# ============================================================
# src/db/repositories/candidate.py
# Candidate Repository
# ============================================================

from typing import Any

from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models.candidate import Candidate


class CandidateRepository:
    """Repository for Candidate CRUD operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, data: dict[str, Any]) -> Candidate:
        """Create new candidate."""
        candidate = Candidate(**data)
        self.session.add(candidate)
        await self.session.flush()
        await self.session.refresh(candidate)
        return candidate

    async def get_by_id(self, candidate_id: int) -> Candidate | None:
        """Get candidate by ID."""
        result = await self.session.execute(
            select(Candidate).where(Candidate.id == candidate_id)
        )
        return result.scalar_one_or_none()

    async def get_by_email(self, email: str) -> Candidate | None:
        """Get candidate by email."""
        result = await self.session.execute(
            select(Candidate).where(Candidate.email == email)
        )
        return result.scalar_one_or_none()

    async def list_all(self, skip: int = 0, limit: int = 100) -> list[Candidate]:
        """List all candidates."""
        result = await self.session.execute(
            select(Candidate)
            .order_by(Candidate.created_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def update(self, candidate_id: int, data: dict[str, Any]) -> Candidate | None:
        """Update candidate."""
        candidate = await self.get_by_id(candidate_id)
        if candidate:
            for key, value in data.items():
                setattr(candidate, key, value)
            await self.session.flush()
        return candidate

    async def update_vector_id(self, candidate_id: int, vector_id: str) -> Candidate | None:
        """Update vector ID."""
        return await self.update(candidate_id, {"vector_id": vector_id})

    async def delete(self, candidate_id: int) -> bool:
        """Delete candidate."""
        result = await self.session.execute(
            delete(Candidate).where(Candidate.id == candidate_id)
        )
        return result.rowcount > 0
