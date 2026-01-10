"""Add normalized CV schema tables

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-01-10 17:15:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

# revision identifiers, used by Alembic.
revision: str = 'b2c3d4e5f6a7'
down_revision: Union[str, Sequence[str], None] = 'a1b2c3d4e5f6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def table_exists(table_name: str) -> bool:
    """Check if a table exists."""
    bind = op.get_bind()
    inspector = inspect(bind)
    return table_name in inspector.get_table_names()


def column_exists(table_name: str, column_name: str) -> bool:
    """Check if a column exists in the table."""
    bind = op.get_bind()
    inspector = inspect(bind)
    if table_name not in inspector.get_table_names():
        return False
    columns = [c['name'] for c in inspector.get_columns(table_name)]
    return column_name in columns


def upgrade() -> None:
    """Create normalized tables for CV data."""
    
    # Add social_links and spoken_languages to candidates if not exists
    if not column_exists('candidates', 'social_links'):
        op.add_column('candidates', sa.Column('social_links', sa.JSON(), nullable=True))
    if not column_exists('candidates', 'spoken_languages'):
        op.add_column('candidates', sa.Column('spoken_languages', sa.JSON(), nullable=True))
    
    # Create skills table
    if not table_exists('skills'):
        op.create_table(
            'skills',
            sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
            sa.Column('candidate_id', sa.Integer(), nullable=False),
            sa.Column('category', sa.String(50), nullable=False),
            sa.Column('name', sa.String(100), nullable=False),
            sa.Column('proficiency', sa.String(20), nullable=True),
            sa.PrimaryKeyConstraint('id'),
            sa.ForeignKeyConstraint(['candidate_id'], ['candidates.id'], ondelete='CASCADE')
        )
        op.create_index('ix_skills_candidate_id', 'skills', ['candidate_id'])
        op.create_index('ix_skills_category', 'skills', ['category'])
    
    # Create experiences table
    if not table_exists('experiences'):
        op.create_table(
            'experiences',
            sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
            sa.Column('candidate_id', sa.Integer(), nullable=False),
            sa.Column('company', sa.String(255), nullable=True),
            sa.Column('role', sa.String(255), nullable=True),
            sa.Column('start_date', sa.String(20), nullable=True),
            sa.Column('end_date', sa.String(20), nullable=True),
            sa.Column('duration_months', sa.Integer(), nullable=True),
            sa.Column('technologies', sa.JSON(), nullable=True),
            sa.Column('achievements', sa.JSON(), nullable=True),
            sa.PrimaryKeyConstraint('id'),
            sa.ForeignKeyConstraint(['candidate_id'], ['candidates.id'], ondelete='CASCADE')
        )
        op.create_index('ix_experiences_candidate_id', 'experiences', ['candidate_id'])
    
    # Create education table
    if not table_exists('education'):
        op.create_table(
            'education',
            sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
            sa.Column('candidate_id', sa.Integer(), nullable=False),
            sa.Column('degree', sa.String(255), nullable=True),
            sa.Column('field', sa.String(255), nullable=True),
            sa.Column('institution', sa.String(255), nullable=True),
            sa.Column('graduation_year', sa.Integer(), nullable=True),
            sa.PrimaryKeyConstraint('id'),
            sa.ForeignKeyConstraint(['candidate_id'], ['candidates.id'], ondelete='CASCADE')
        )
        op.create_index('ix_education_candidate_id', 'education', ['candidate_id'])
    
    # Create projects table
    if not table_exists('projects'):
        op.create_table(
            'projects',
            sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
            sa.Column('candidate_id', sa.Integer(), nullable=False),
            sa.Column('name', sa.String(255), nullable=True),
            sa.Column('description', sa.Text(), nullable=True),
            sa.Column('technologies', sa.JSON(), nullable=True),
            sa.Column('role', sa.String(255), nullable=True),
            sa.Column('outcome', sa.Text(), nullable=True),
            sa.PrimaryKeyConstraint('id'),
            sa.ForeignKeyConstraint(['candidate_id'], ['candidates.id'], ondelete='CASCADE')
        )
        op.create_index('ix_projects_candidate_id', 'projects', ['candidate_id'])
    
    # Create certifications table
    if not table_exists('certifications'):
        op.create_table(
            'certifications',
            sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
            sa.Column('candidate_id', sa.Integer(), nullable=False),
            sa.Column('name', sa.String(255), nullable=False),
            sa.Column('issuer', sa.String(255), nullable=True),
            sa.Column('year', sa.Integer(), nullable=True),
            sa.PrimaryKeyConstraint('id'),
            sa.ForeignKeyConstraint(['candidate_id'], ['candidates.id'], ondelete='CASCADE')
        )
        op.create_index('ix_certifications_candidate_id', 'certifications', ['candidate_id'])
    
    # Create red_flags table
    if not table_exists('red_flags'):
        op.create_table(
            'red_flags',
            sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
            sa.Column('candidate_id', sa.Integer(), nullable=False),
            sa.Column('type', sa.String(50), nullable=False),
            sa.Column('severity', sa.String(20), nullable=False),
            sa.Column('evidence', sa.Text(), nullable=True),
            sa.PrimaryKeyConstraint('id'),
            sa.ForeignKeyConstraint(['candidate_id'], ['candidates.id'], ondelete='CASCADE')
        )
        op.create_index('ix_red_flags_candidate_id', 'red_flags', ['candidate_id'])


def downgrade() -> None:
    """Drop normalized tables."""
    
    tables_to_drop = ['red_flags', 'certifications', 'projects', 'education', 'experiences', 'skills']
    
    for table in tables_to_drop:
        if table_exists(table):
            op.drop_table(table)
    
    # Remove new columns from candidates
    if column_exists('candidates', 'social_links'):
        op.drop_column('candidates', 'social_links')
    if column_exists('candidates', 'spoken_languages'):
        op.drop_column('candidates', 'spoken_languages')
