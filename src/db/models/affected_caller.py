# src/db/models/affected_caller.py
from datetime import datetime
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from src.db.connection import Base


class AffectedCaller(Base):
    """Code affected by a breaking change."""

    __tablename__ = "affected_callers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    breaking_change_id: Mapped[int] = mapped_column(Integer, ForeignKey("breaking_changes.id", ondelete="CASCADE"), nullable=False)

    file_path: Mapped[str] = mapped_column(String(1000), nullable=False)
    line_number: Mapped[int | None] = mapped_column(Integer)
    call_text: Mapped[str | None] = mapped_column(Text)
    break_reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    breaking_change: Mapped["BreakingChange"] = relationship("BreakingChange", back_populates="affected_callers")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "file_path": self.file_path,
            "line_number": self.line_number,
            "call_text": self.call_text,
            "break_reason": self.break_reason,
        }
