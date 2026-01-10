# ============================================================
# src/api/deps.py
# FastAPI Dependencies
# ============================================================

from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from src.db import get_db
from src.db.repositories import CandidateRepository, JobRepository
from src.ai.services import CVExtractor, PDFExtractor, CSVFilterService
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


def get_job_repo(session: DBSession) -> JobRepository:
    """Get job repository."""
    return JobRepository(session)


CandidateRepo = Annotated[CandidateRepository, Depends(get_candidate_repo)]
JobRepo = Annotated[JobRepository, Depends(get_job_repo)]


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


# Type aliases for services (define these BEFORE using in function signatures)
CVExtractorDep = Annotated[CVExtractor, Depends(get_cv_extractor)]
PDFExtractorDep = Annotated[PDFExtractor, Depends(get_pdf_extractor)]
VectorServiceDep = Annotated[CandidateVectorService, Depends(get_vector_service)]


# CSV Filter depends on VectorServiceDep, so define after the type alias
def get_csv_filter_service(vector_service: VectorServiceDep) -> CSVFilterService:
    """Get CSV filter service with embedder."""
    return CSVFilterService(embedder=vector_service.embedder)


CSVFilterDep = Annotated[CSVFilterService, Depends(get_csv_filter_service)]


