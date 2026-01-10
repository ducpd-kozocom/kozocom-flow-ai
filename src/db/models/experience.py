# ============================================================
# src/db/models/experience.py
# Experience SQLAlchemy Model
# ============================================================

from sqlalchemy import ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.connection import Base


class Experience(Base):
    """Work experience model linked to candidate."""

    __tablename__ = "experiences"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(Integer, ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False)
    
    company: Mapped[str | None] = mapped_column(String(255))
    role: Mapped[str | None] = mapped_column(String(255))
    start_date: Mapped[str | None] = mapped_column(String(20))  # YYYY-MM format
    end_date: Mapped[str | None] = mapped_column(String(20))    # YYYY-MM or "present"
    duration_months: Mapped[int | None] = mapped_column(Integer)
    technologies: Mapped[list | None] = mapped_column(JSON)
    achievements: Mapped[list | None] = mapped_column(JSON)

    # Relationship back to candidate
    candidate = relationship("Candidate", back_populates="experiences")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "company": self.company,
            "role": self.role,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "duration_months": self.duration_months,
            "technologies": self.technologies or [],
            "achievements": self.achievements or []
        }
