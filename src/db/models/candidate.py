# ============================================================
# src/db/models/candidate.py
# Candidate SQLAlchemy Model
# ============================================================

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import JSON, DateTime, Integer, Numeric, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from src.db.connection import Base


class Candidate(Base):
    """Candidate model for CV/resume data."""

    __tablename__ = "candidates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # Basic Info
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[str | None] = mapped_column(String(255))
    phone: Mapped[str | None] = mapped_column(String(50))
    current_role: Mapped[str | None] = mapped_column(String(100))

    # Experience & Skills
    years_experience: Mapped[int | None] = mapped_column(Integer)
    skills: Mapped[list[str] | None] = mapped_column(JSON)
    education: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    work_history: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)

    # CV Data
    raw_cv_text: Mapped[str | None] = mapped_column(Text)
    summary: Mapped[str | None] = mapped_column(Text)

    # Scoring & Vector
    match_score: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))
    hr_score: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))
    hr_score_breakdown: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    vector_id: Mapped[str | None] = mapped_column(String(255))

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
            "name": self.name,
            "email": self.email,
            "phone": self.phone,
            "current_role": self.current_role,
            "years_experience": self.years_experience,
            "skills": self.skills,
            "education": self.education,
            "work_history": self.work_history,
            "summary": self.summary,
            "match_score": float(self.match_score) if self.match_score else None,
            "hr_score": float(self.hr_score) if self.hr_score else None,
            "hr_score_breakdown": self.hr_score_breakdown,
            "vector_id": self.vector_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

