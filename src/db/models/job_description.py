# ============================================================
# src/db/models/job_description.py
# Job Description SQLAlchemy Model
# ============================================================

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from src.db.connection import Base


class JobDescription(Base):
    """Job Description model for storing hiring requirements."""

    __tablename__ = "job_descriptions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # Basic Info
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    department: Mapped[str | None] = mapped_column(String(100))

    # Skills Requirements
    required_skills: Mapped[list[str] | None] = mapped_column(JSON)
    nice_to_have_skills: Mapped[list[str] | None] = mapped_column(JSON)

    # Experience Requirements
    min_years_experience: Mapped[int | None] = mapped_column(Integer)
    max_years_experience: Mapped[int | None] = mapped_column(Integer)

    # Additional Requirements
    education_requirements: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    location: Mapped[str | None] = mapped_column(String(255))
    remote_allowed: Mapped[bool | None] = mapped_column(default=False)

    # Status
    is_active: Mapped[bool] = mapped_column(default=True)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now()
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "department": self.department,
            "required_skills": self.required_skills,
            "nice_to_have_skills": self.nice_to_have_skills,
            "min_years_experience": self.min_years_experience,
            "max_years_experience": self.max_years_experience,
            "education_requirements": self.education_requirements,
            "location": self.location,
            "remote_allowed": self.remote_allowed,
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def to_requirements(self) -> dict[str, Any]:
        """Convert to job requirements format for scoring engine."""
        return {
            "title": self.title,
            "required_skills": self.required_skills or [],
            "nice_to_have_skills": self.nice_to_have_skills or [],
            "min_years_experience": self.min_years_experience,
            "max_years_experience": self.max_years_experience,
        }
