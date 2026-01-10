"""Drop legacy JSON columns from candidates table

Revision ID: c3d4e5f6a7b8
Revises: b2c3d4e5f6a7
Create Date: 2026-01-10 18:04:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

# revision identifiers, used by Alembic.
revision: str = 'c3d4e5f6a7b8'
down_revision: Union[str, Sequence[str], None] = 'b2c3d4e5f6a7'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def column_exists(table_name: str, column_name: str) -> bool:
    """Check if a column exists in the table."""
    bind = op.get_bind()
    inspector = inspect(bind)
    if table_name not in inspector.get_table_names():
        return False
    columns = [c['name'] for c in inspector.get_columns(table_name)]
    return column_name in columns


def upgrade() -> None:
    """Drop legacy JSON columns that now have their own tables."""
    
    # These columns are now in normalized tables
    columns_to_drop = [
        'skills',           # Now in skills table
        'education',        # Now in education table  
        'work_history',     # Now in experiences table
        'skills_structured', # Was intermediate, now in skills table
        'experiences',      # Duplicate, now in experiences table
        'certifications',   # Now in certifications table
        'projects',         # Now in projects table
        'red_flags',        # Now in red_flags table
        'languages',        # Renamed to spoken_languages
        
        # Old columns from previous schema
        'linkedin',         # Now in social_links JSON
        'github',           # Now in social_links JSON
        'portfolio',        # Now in social_links JSON
    ]
    
    for col in columns_to_drop:
        if column_exists('candidates', col):
            op.drop_column('candidates', col)


def downgrade() -> None:
    """Re-add legacy JSON columns (data will be lost)."""
    
    # Note: This will create empty columns, original data is lost
    if not column_exists('candidates', 'skills'):
        op.add_column('candidates', sa.Column('skills', sa.JSON(), nullable=True))
    if not column_exists('candidates', 'education'):
        op.add_column('candidates', sa.Column('education', sa.JSON(), nullable=True))
    if not column_exists('candidates', 'work_history'):
        op.add_column('candidates', sa.Column('work_history', sa.JSON(), nullable=True))
