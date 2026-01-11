# src/db/models/pr_review.py
from datetime import datetime
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from src.db.connection import Base


class PRReview(Base):
    """Code review result for a PR."""

    __tablename__ = "pr_reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    repository_id: Mapped[int] = mapped_column(Integer, ForeignKey("repositories.id", ondelete="CASCADE"), nullable=False)

    pr_number: Mapped[int] = mapped_column(Integer, nullable=False)
    pr_title: Mapped[str | None] = mapped_column(String(500))
    pr_author: Mapped[str | None] = mapped_column(String(255))
    base_branch: Mapped[str | None] = mapped_column(String(255))
    head_branch: Mapped[str | None] = mapped_column(String(255))

    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending/in_progress/completed/failed/skipped
    skip_reason: Mapped[str | None] = mapped_column(Text)

    total_files: Mapped[int] = mapped_column(Integer, default=0)
    total_changes: Mapped[int] = mapped_column(Integer, default=0)
    total_comments: Mapped[int] = mapped_column(Integer, default=0)
    count_critical: Mapped[int] = mapped_column(Integer, default=0)
    count_warning: Mapped[int] = mapped_column(Integer, default=0)

    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    repository: Mapped["Repository"] = relationship("Repository", back_populates="reviews")
    breaking_changes: Mapped[list["BreakingChange"]] = relationship("BreakingChange", back_populates="review", cascade="all, delete-orphan")
    comments: Mapped[list["ReviewComment"]] = relationship("ReviewComment", back_populates="review", cascade="all, delete-orphan")

    @property
    def pr_link(self) -> str:
        return f"https://github.com/{self.repository.full_name}/pull/{self.pr_number}" if self.repository else ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "repository_id": self.repository_id,
            "pr_number": self.pr_number,
            "pr_title": self.pr_title,
            "pr_author": self.pr_author,
            "pr_link": self.pr_link,
            "base_branch": self.base_branch,
            "head_branch": self.head_branch,
            "status": self.status,
            "skip_reason": self.skip_reason,
            "total_files": self.total_files,
            "total_changes": self.total_changes,
            "total_comments": self.total_comments,
            "count_critical": self.count_critical,
            "count_warning": self.count_warning,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
