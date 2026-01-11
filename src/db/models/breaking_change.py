# src/db/models/breaking_change.py
from datetime import datetime
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from src.db.connection import Base


class BreakingChange(Base):
    """A breaking change detected in PR."""

    __tablename__ = "breaking_changes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    review_id: Mapped[int] = mapped_column(Integer, ForeignKey("pr_reviews.id", ondelete="CASCADE"), nullable=False)

    file_path: Mapped[str] = mapped_column(String(1000), nullable=False)
    line_number: Mapped[int | None] = mapped_column(Integer)
    entity_type: Mapped[str | None] = mapped_column(String(50))
    entity_name: Mapped[str | None] = mapped_column(String(255))
    class_name: Mapped[str | None] = mapped_column(String(255))
    change_type: Mapped[str | None] = mapped_column(String(50))
    change_detail: Mapped[str | None] = mapped_column(Text)
    old_definition: Mapped[str | None] = mapped_column(Text)
    new_definition: Mapped[str | None] = mapped_column(Text)
    severity: Mapped[str] = mapped_column(String(20), default="warning")
    affected_count: Mapped[int] = mapped_column(Integer, default=0)
    recommendation: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    review: Mapped["PRReview"] = relationship("PRReview", back_populates="breaking_changes")
    affected_callers: Mapped[list["AffectedCaller"]] = relationship("AffectedCaller", back_populates="breaking_change", cascade="all, delete-orphan")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "file_path": self.file_path,
            "line_number": self.line_number,
            "entity_type": self.entity_type,
            "entity_name": self.entity_name,
            "class_name": self.class_name,
            "change_type": self.change_type,
            "change_detail": self.change_detail,
            "old_definition": self.old_definition,
            "new_definition": self.new_definition,
            "severity": self.severity,
            "affected_count": self.affected_count,
            "recommendation": self.recommendation,
            "affected_callers": [c.to_dict() for c in self.affected_callers] if self.affected_callers else [],
        }
