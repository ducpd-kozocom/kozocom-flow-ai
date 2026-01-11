# src/db/repositories/review_repository.py
from datetime import datetime, timedelta
from typing import Any
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.db.models import Repository, PRReview, BreakingChange, AffectedCaller, ReviewComment


class ReviewRepository:
    """Repository for code review operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    # ─────────────────────────────────────────────────────────────
    # Repository
    # ─────────────────────────────────────────────────────────────
    async def get_or_create_repo(self, owner: str, name: str, installation_id: int) -> Repository:
        """Get existing repo or create new one."""
        result = await self.session.execute(
            select(Repository).where(Repository.owner == owner, Repository.name == name)
        )
        repo = result.scalar_one_or_none()
        if not repo:
            repo = Repository(owner=owner, name=name, installation_id=installation_id)
            self.session.add(repo)
            await self.session.flush()
        return repo

    # ─────────────────────────────────────────────────────────────
    # PR Review
    # ─────────────────────────────────────────────────────────────
    async def create_review(self, data: dict[str, Any]) -> PRReview:
        """Create new PR review."""
        review = PRReview(**data)
        self.session.add(review)
        await self.session.flush()
        await self.session.refresh(review)
        return review

    async def get_review(self, review_id: int) -> PRReview | None:
        """Get review with all relations."""
        result = await self.session.execute(
            select(PRReview)
            .options(selectinload(PRReview.repository), selectinload(PRReview.breaking_changes).selectinload(BreakingChange.affected_callers), selectinload(PRReview.comments))
            .where(PRReview.id == review_id)
        )
        return result.scalar_one_or_none()

    async def get_review_by_pr(self, repository_id: int, pr_number: int) -> PRReview | None:
        """Get review by repo and PR number."""
        result = await self.session.execute(
            select(PRReview).where(PRReview.repository_id == repository_id, PRReview.pr_number == pr_number)
        )
        return result.scalar_one_or_none()

    async def list_reviews(self, skip: int = 0, limit: int = 20, period: str | None = None) -> list[PRReview]:
        """List reviews with optional period filter."""
        query = select(PRReview).options(selectinload(PRReview.repository)).order_by(PRReview.created_at.desc())
        if period:
            days = {"week": 7, "month": 30, "quarter": 90}.get(period, 30)
            query = query.where(PRReview.created_at >= datetime.now() - timedelta(days=days))
        result = await self.session.execute(query.offset(skip).limit(limit))
        return list(result.scalars().all())

    async def update_review(self, review_id: int, data: dict[str, Any]) -> PRReview | None:
        """Update review."""
        review = await self.get_review(review_id)
        if review:
            for k, v in data.items():
                setattr(review, k, v)
            await self.session.flush()
        return review

    # ─────────────────────────────────────────────────────────────
    # Breaking Changes & Comments
    # ─────────────────────────────────────────────────────────────
    async def add_breaking_change(self, review_id: int, data: dict[str, Any], callers: list[dict] | None = None) -> BreakingChange:
        """Add breaking change with affected callers."""
        bc = BreakingChange(review_id=review_id, **data)
        self.session.add(bc)
        await self.session.flush()
        if callers:
            for c in callers:
                self.session.add(AffectedCaller(breaking_change_id=bc.id, **c))
            bc.affected_count = len(callers)
            await self.session.flush()
        return bc

    async def add_comment(self, review_id: int, data: dict[str, Any]) -> ReviewComment:
        """Add review comment."""
        comment = ReviewComment(review_id=review_id, **data)
        self.session.add(comment)
        await self.session.flush()
        return comment

    # ─────────────────────────────────────────────────────────────
    # Stats
    # ─────────────────────────────────────────────────────────────
    async def get_stats(self, period: str | None = None) -> dict[str, Any]:
        """Get review statistics."""
        days = {"week": 7, "month": 30, "quarter": 90}.get(period or "month", 30)
        since = datetime.now() - timedelta(days=days)

        result = await self.session.execute(
            select(
                func.count(PRReview.id).label("total"),
                func.sum(PRReview.count_critical + PRReview.count_warning).label("errors"),
                func.sum(PRReview.count_critical).label("critical"),
            )
            .where(PRReview.status == "completed", PRReview.created_at >= since)
        )
        row = result.one()
        total = row.total or 0
        errors = row.errors or 0

        return {
            "totalReviews": total,
            "totalErrors": errors,
            "avgErrorsPerReview": round(errors / total, 1) if total else 0,
            "securityIssues": row.critical or 0,
        }

    async def get_developer_stats(self, period: str | None = None, limit: int = 10) -> list[dict]:
        """Get errors by developer."""
        days = {"week": 7, "month": 30, "quarter": 90}.get(period or "month", 30)
        since = datetime.now() - timedelta(days=days)
        colors = ["#6366f1", "#8b5cf6", "#ec4899", "#f59e0b", "#10b981", "#3b82f6", "#ef4444", "#84cc16", "#06b6d4", "#f97316"]

        result = await self.session.execute(
            select(PRReview.pr_author, func.sum(PRReview.count_critical + PRReview.count_warning).label("errors"))
            .where(PRReview.status == "completed", PRReview.created_at >= since, PRReview.pr_author.isnot(None))
            .group_by(PRReview.pr_author)
            .order_by(func.sum(PRReview.count_critical + PRReview.count_warning).desc())
            .limit(limit)
        )
        return [{"name": r.pr_author, "errors": r.errors or 0, "color": colors[i % len(colors)]} for i, r in enumerate(result.all())]

    async def get_weekly_trend(self, weeks: int = 8) -> list[dict]:
        """Get weekly error trend."""
        since = datetime.now() - timedelta(weeks=weeks)
        week_col = func.date_trunc("week", PRReview.created_at).label("week")
        result = await self.session.execute(
            select(week_col, func.sum(PRReview.count_critical + PRReview.count_warning).label("errors"))
            .where(PRReview.status == "completed", PRReview.created_at >= since)
            .group_by(week_col)
            .order_by(week_col)
        )
        return [{"week": r.week.strftime("%b %d") if r.week else "", "errors": r.errors or 0} for r in result.all()]
