# src/db/models/repository.py
from datetime import datetime
from sqlalchemy import BigInteger, Boolean, DateTime, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship
from src.db.connection import Base


class Repository(Base):
    """GitHub repository connected for code review."""

    __tablename__ = "repositories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    owner: Mapped[str] = mapped_column(String(255), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    installation_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    connected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_review_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    reviews: Mapped[list["PRReview"]] = relationship("PRReview", back_populates="repository", cascade="all, delete-orphan")

    __table_args__ = ({"sqlite_autoincrement": True},)

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "owner": self.owner,
            "name": self.name,
            "full_name": self.full_name,
            "installation_id": self.installation_id,
            "is_active": self.is_active,
            "connected_at": self.connected_at.isoformat() if self.connected_at else None,
            "last_review_at": self.last_review_at.isoformat() if self.last_review_at else None,
        }
