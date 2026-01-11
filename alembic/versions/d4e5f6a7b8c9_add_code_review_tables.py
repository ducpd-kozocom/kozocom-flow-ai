"""add code review tables

Revision ID: d4e5f6a7b8c9
Revises: c3d4e5f6a7b8
Create Date: 2026-01-11

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = 'd4e5f6a7b8c9'
down_revision: str | None = 'c3d4e5f6a7b8'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        'repositories',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('owner', sa.String(255), nullable=False),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('installation_id', sa.BigInteger(), nullable=False),
        sa.Column('is_active', sa.Boolean(), server_default='true'),
        sa.Column('connected_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('last_review_at', sa.DateTime(timezone=True)),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('owner', 'name', name='uq_repositories_owner_name'),
    )

    op.create_table(
        'pr_reviews',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('repository_id', sa.Integer(), nullable=False),
        sa.Column('pr_number', sa.Integer(), nullable=False),
        sa.Column('pr_title', sa.String(500)),
        sa.Column('pr_author', sa.String(255)),
        sa.Column('base_branch', sa.String(255)),
        sa.Column('head_branch', sa.String(255)),
        sa.Column('status', sa.String(20), server_default='pending'),
        sa.Column('skip_reason', sa.Text()),
        sa.Column('total_files', sa.Integer(), server_default='0'),
        sa.Column('total_changes', sa.Integer(), server_default='0'),
        sa.Column('total_comments', sa.Integer(), server_default='0'),
        sa.Column('count_critical', sa.Integer(), server_default='0'),
        sa.Column('count_warning', sa.Integer(), server_default='0'),
        sa.Column('started_at', sa.DateTime(timezone=True)),
        sa.Column('completed_at', sa.DateTime(timezone=True)),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.ForeignKeyConstraint(['repository_id'], ['repositories.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('repository_id', 'pr_number', name='uq_pr_reviews_repo_pr'),
    )
    op.create_index('ix_pr_reviews_author', 'pr_reviews', ['pr_author'])
    op.create_index('ix_pr_reviews_status', 'pr_reviews', ['status'])
    op.create_index('ix_pr_reviews_created', 'pr_reviews', ['created_at'])

    op.create_table(
        'breaking_changes',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('review_id', sa.Integer(), nullable=False),
        sa.Column('file_path', sa.String(1000), nullable=False),
        sa.Column('line_number', sa.Integer()),
        sa.Column('entity_type', sa.String(50)),
        sa.Column('entity_name', sa.String(255)),
        sa.Column('class_name', sa.String(255)),
        sa.Column('change_type', sa.String(50)),
        sa.Column('change_detail', sa.Text()),
        sa.Column('old_definition', sa.Text()),
        sa.Column('new_definition', sa.Text()),
        sa.Column('severity', sa.String(20), server_default='warning'),
        sa.Column('affected_count', sa.Integer(), server_default='0'),
        sa.Column('recommendation', sa.Text()),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.ForeignKeyConstraint(['review_id'], ['pr_reviews.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_breaking_changes_review', 'breaking_changes', ['review_id'])

    op.create_table(
        'affected_callers',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('breaking_change_id', sa.Integer(), nullable=False),
        sa.Column('file_path', sa.String(1000), nullable=False),
        sa.Column('line_number', sa.Integer()),
        sa.Column('call_text', sa.Text()),
        sa.Column('break_reason', sa.Text()),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.ForeignKeyConstraint(['breaking_change_id'], ['breaking_changes.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )

    op.create_table(
        'review_comments',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('review_id', sa.Integer(), nullable=False),
        sa.Column('file_path', sa.String(1000), nullable=False),
        sa.Column('line_number', sa.Integer()),
        sa.Column('severity', sa.String(20)),
        sa.Column('message', sa.Text()),
        sa.Column('recommendation', sa.Text()),
        sa.Column('affected_files', sa.JSON()),
        sa.Column('github_comment_id', sa.BigInteger()),
        sa.Column('published_at', sa.DateTime(timezone=True)),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.ForeignKeyConstraint(['review_id'], ['pr_reviews.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_review_comments_review', 'review_comments', ['review_id'])


def downgrade() -> None:
    op.drop_table('review_comments')
    op.drop_table('affected_callers')
    op.drop_table('breaking_changes')
    op.drop_table('pr_reviews')
    op.drop_table('repositories')
