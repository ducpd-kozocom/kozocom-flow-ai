# ============================================================
# src/api/deps.py
# FastAPI Dependencies
# ============================================================

from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from src.db import get_db
from src.db.repositories import CandidateRepository
from src.ai.services import CVExtractor, PDFExtractor
from src.vector.services import CandidateVectorService


# Database session dependency
async def get_session() -> AsyncSession:
    """Get database session."""
    async for session in get_db():
        yield session


# Type aliases for dependency injection
DBSession = Annotated[AsyncSession, Depends(get_session)]


# Repository dependencies
def get_candidate_repo(session: DBSession) -> CandidateRepository:
    """Get candidate repository."""
    return CandidateRepository(session)


CandidateRepo = Annotated[CandidateRepository, Depends(get_candidate_repo)]


# Service dependencies
def get_cv_extractor() -> CVExtractor:
    """Get CV extractor service."""
    return CVExtractor()


def get_pdf_extractor() -> PDFExtractor:
    """Get PDF extractor service."""
    return PDFExtractor()


def get_vector_service() -> CandidateVectorService:
    """Get candidate vector service."""
    return CandidateVectorService()


CVExtractorDep = Annotated[CVExtractor, Depends(get_cv_extractor)]
PDFExtractorDep = Annotated[PDFExtractor, Depends(get_pdf_extractor)]
VectorServiceDep = Annotated[CandidateVectorService, Depends(get_vector_service)]
