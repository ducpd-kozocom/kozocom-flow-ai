# src/api/routes/repositories.py
from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db import get_db
from src.db.models import Repository

router = APIRouter(prefix="/repositories", tags=["Repositories"])


async def get_session():
    async for session in get_db():
        yield session

DBSession = Annotated[AsyncSession, Depends(get_session)]


@router.get("")
async def list_repositories(session: DBSession) -> list[dict]:
    """List all repositories."""
    result = await session.execute(select(Repository).order_by(Repository.last_review_at.desc().nullslast()))
    return [r.to_dict() for r in result.scalars().all()]


@router.get("/{repo_id}")
async def get_repository(repo_id: int, session: DBSession) -> dict:
    """Get repository by ID."""
    repo = await session.get(Repository, repo_id)
    if not repo:
        raise HTTPException(404, "Repository not found")
    return repo.to_dict()
