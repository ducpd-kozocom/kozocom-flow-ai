# ============================================================
# src/db/models/education.py
# Education SQLAlchemy Model
# ============================================================

from sqlalchemy import ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.connection import Base


class Education(Base):
    """Education model linked to candidate."""

    __tablename__ = "education"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(Integer, ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False)
    
    degree: Mapped[str | None] = mapped_column(String(255))
    field: Mapped[str | None] = mapped_column(String(255))
    institution: Mapped[str | None] = mapped_column(String(255))
    graduation_year: Mapped[int | None] = mapped_column(Integer)

    # Relationship back to candidate
    candidate = relationship("Candidate", back_populates="education_records")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "degree": self.degree,
            "field": self.field,
            "institution": self.institution,
            "graduation_year": self.graduation_year
        }
