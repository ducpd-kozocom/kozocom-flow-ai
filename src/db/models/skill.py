# ============================================================
# src/db/models/skill.py
# Skill SQLAlchemy Model
# ============================================================

from sqlalchemy import ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.connection import Base


class Skill(Base):
    """Skill model linked to candidate."""

    __tablename__ = "skills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(Integer, ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False)
    
    category: Mapped[str] = mapped_column(String(50), nullable=False)  # programming_language, framework, etc.
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    proficiency: Mapped[str | None] = mapped_column(String(20))  # beginner, intermediate, advanced, expert

    # Relationship back to candidate
    candidate = relationship("Candidate", back_populates="skill_records")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "category": self.category,
            "name": self.name,
            "proficiency": self.proficiency
        }
