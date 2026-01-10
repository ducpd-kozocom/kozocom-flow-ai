# ============================================================
# src/db/models/red_flag.py
# RedFlag SQLAlchemy Model
# ============================================================

from sqlalchemy import ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.connection import Base


class RedFlag(Base):
    """Red flag model linked to candidate."""

    __tablename__ = "red_flags"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(Integer, ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False)
    
    type: Mapped[str] = mapped_column(String(50), nullable=False)  # job_hopping, experience_gap, etc.
    severity: Mapped[str] = mapped_column(String(20), nullable=False)  # low, medium, high
    evidence: Mapped[str | None] = mapped_column(Text)

    # Relationship back to candidate
    candidate = relationship("Candidate", back_populates="red_flags")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "severity": self.severity,
            "evidence": self.evidence
        }
