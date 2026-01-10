"""Add enhanced CV extraction schema columns

Revision ID: a1b2c3d4e5f6
Revises: 559d84477a0b
Create Date: 2026-01-10 16:47:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

# revision identifiers, used by Alembic.
revision: str = 'a1b2c3d4e5f6'
down_revision: Union[str, Sequence[str], None] = '559d84477a0b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def column_exists(table_name: str, column_name: str) -> bool:
    """Check if a column exists in the table."""
    bind = op.get_bind()
    inspector = inspect(bind)
    columns = [c['name'] for c in inspector.get_columns(table_name)]
    return column_name in columns


def upgrade() -> None:
    """Add new columns for enhanced CV extraction schema (idempotent)."""
    
    # Core Identity columns
    if not column_exists('candidates', 'location'):
        op.add_column('candidates', sa.Column('location', sa.String(255), nullable=True))
    if not column_exists('candidates', 'linkedin'):
        op.add_column('candidates', sa.Column('linkedin', sa.String(500), nullable=True))
    if not column_exists('candidates', 'github'):
        op.add_column('candidates', sa.Column('github', sa.String(500), nullable=True))
    if not column_exists('candidates', 'portfolio'):
        op.add_column('candidates', sa.Column('portfolio', sa.String(500), nullable=True))
    
    # Professional Profile columns
    if not column_exists('candidates', 'seniority_level'):
        op.add_column('candidates', sa.Column('seniority_level', sa.String(50), nullable=True))
    
    # Skills structured
    if not column_exists('candidates', 'skills_structured'):
        op.add_column('candidates', sa.Column('skills_structured', sa.JSON(), nullable=True))
    
    # Experience
    if not column_exists('candidates', 'experiences'):
        op.add_column('candidates', sa.Column('experiences', sa.JSON(), nullable=True))
    
    # Certifications
    if not column_exists('candidates', 'certifications'):
        op.add_column('candidates', sa.Column('certifications', sa.JSON(), nullable=True))
    
    # Projects
    if not column_exists('candidates', 'projects'):
        op.add_column('candidates', sa.Column('projects', sa.JSON(), nullable=True))
    
    # Meta
    if not column_exists('candidates', 'languages'):
        op.add_column('candidates', sa.Column('languages', sa.JSON(), nullable=True))
    if not column_exists('candidates', 'availability'):
        op.add_column('candidates', sa.Column('availability', sa.String(50), nullable=True))
    
    # Red Flags
    if not column_exists('candidates', 'red_flags'):
        op.add_column('candidates', sa.Column('red_flags', sa.JSON(), nullable=True))
    if not column_exists('candidates', 'risk_summary'):
        op.add_column('candidates', sa.Column('risk_summary', sa.Text(), nullable=True))


def downgrade() -> None:
    """Remove enhanced CV extraction schema columns."""
    
    columns_to_drop = [
        'risk_summary', 'red_flags', 'availability', 'languages',
        'projects', 'certifications', 'experiences', 'skills_structured',
        'seniority_level', 'portfolio', 'github', 'linkedin', 'location'
    ]
    
    for col in columns_to_drop:
        if column_exists('candidates', col):
            op.drop_column('candidates', col)
