# ============================================================
# src/db/models/candidate.py
# Candidate SQLAlchemy Model - Normalized with Relationships
# ============================================================

from datetime import datetime
from decimal import Decimal
from typing import Any, TYPE_CHECKING

from sqlalchemy import JSON, DateTime, Integer, Numeric, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.connection import Base

if TYPE_CHECKING:
    from src.db.models.skill import Skill
    from src.db.models.experience import Experience
    from src.db.models.education import Education
    from src.db.models.project import Project
    from src.db.models.certification import Certification
    from src.db.models.red_flag import RedFlag


class Candidate(Base):
    """Candidate profile model with relationships to normalized tables."""

    __tablename__ = "candidates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # ─────────────────────────────────────────────────────────────
    # Core Identity
    # ─────────────────────────────────────────────────────────────
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[str | None] = mapped_column(String(255))
    phone: Mapped[str | None] = mapped_column(String(50))
    location: Mapped[str | None] = mapped_column(String(255))
    
    # Social links merged into single JSON
    social_links: Mapped[dict | None] = mapped_column(JSON)
    # Schema: {linkedin, github, portfolio, other: []}

    # ─────────────────────────────────────────────────────────────
    # Professional Profile
    # ─────────────────────────────────────────────────────────────
    current_role: Mapped[str | None] = mapped_column(String(255))
    seniority_level: Mapped[str | None] = mapped_column(String(50))
    years_experience: Mapped[int | None] = mapped_column(Integer)
    summary: Mapped[str | None] = mapped_column(Text)

    # ─────────────────────────────────────────────────────────────
    # Meta
    # ─────────────────────────────────────────────────────────────
    spoken_languages: Mapped[list | None] = mapped_column(JSON)
    availability: Mapped[str | None] = mapped_column(String(50))
    risk_summary: Mapped[str | None] = mapped_column(Text)

    # ─────────────────────────────────────────────────────────────
    # CV Data
    # ─────────────────────────────────────────────────────────────
    raw_cv_text: Mapped[str | None] = mapped_column(Text)

    # ─────────────────────────────────────────────────────────────
    # Scoring & Vector (kept for backward compatibility)
    # ─────────────────────────────────────────────────────────────
    match_score: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))
    hr_score: Mapped[Decimal | None] = mapped_column(Numeric(5, 2))
    hr_score_breakdown: Mapped[dict | None] = mapped_column(JSON)
    vector_id: Mapped[str | None] = mapped_column(String(255))

    # ─────────────────────────────────────────────────────────────
    # Timestamps
    # ─────────────────────────────────────────────────────────────
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now()
    )

    # ─────────────────────────────────────────────────────────────
    # Relationships to normalized tables
    # ─────────────────────────────────────────────────────────────
    skill_records: Mapped[list["Skill"]] = relationship(
        "Skill", back_populates="candidate", cascade="all, delete-orphan", lazy="selectin"
    )
    experiences: Mapped[list["Experience"]] = relationship(
        "Experience", back_populates="candidate", cascade="all, delete-orphan", lazy="selectin"
    )
    education_records: Mapped[list["Education"]] = relationship(
        "Education", back_populates="candidate", cascade="all, delete-orphan", lazy="selectin"
    )
    projects: Mapped[list["Project"]] = relationship(
        "Project", back_populates="candidate", cascade="all, delete-orphan", lazy="selectin"
    )
    certifications: Mapped[list["Certification"]] = relationship(
        "Certification", back_populates="candidate", cascade="all, delete-orphan", lazy="selectin"
    )
    red_flags: Mapped[list["RedFlag"]] = relationship(
        "RedFlag", back_populates="candidate", cascade="all, delete-orphan", lazy="selectin"
    )

    def get_all_skills_flat(self) -> list[str]:
        """Get all skills as a flat list from skill_records."""
        if self.skill_records:
            return [s.name for s in self.skill_records]
        return []

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary with all related data."""
        return {
            "id": self.id,
            # Core Identity
            "name": self.name,
            "email": self.email,
            "phone": self.phone,
            "location": self.location,
            "social_links": self.social_links,
            # Professional Profile
            "current_role": self.current_role,
            "seniority_level": self.seniority_level,
            "years_experience": self.years_experience,
            "summary": self.summary,
            # Meta
            "spoken_languages": self.spoken_languages,
            "availability": self.availability,
            "risk_summary": self.risk_summary,
            # Skills (from relationships)
            "skills": self.get_all_skills_flat(),
            "skill_details": [s.to_dict() for s in self.skill_records] if self.skill_records else [],
            # Experiences (from relationships)
            "experiences": [e.to_dict() for e in self.experiences] if self.experiences else [],
            # Education (from relationships)
            "education": [e.to_dict() for e in self.education_records] if self.education_records else [],
            # Projects (from relationships)
            "projects": [p.to_dict() for p in self.projects] if self.projects else [],
            # Certifications (from relationships)
            "certifications": [c.to_dict() for c in self.certifications] if self.certifications else [],
            # Red Flags (from relationships)
            "red_flags": [r.to_dict() for r in self.red_flags] if self.red_flags else [],
            # Scores
            "match_score": float(self.match_score) if self.match_score else None,
            "hr_score": float(self.hr_score) if self.hr_score else None,
            "hr_score_breakdown": self.hr_score_breakdown,
            "vector_id": self.vector_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
