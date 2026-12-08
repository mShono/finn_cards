"""drop ingest_cache

Revision ID: 9d2e4b7a1c58
Revises: 5e1b7c3d9a42
Create Date: 2026-12-08 12:00:00.000000

Plan 2026-11-20-kirjakaveri-reader, "П11" (Т5): the conversational /add
is gone, and with it the only reader and writer of its reply cache.
Russian instructions (Т4) are not cached - they are not repeated.

The downgrade makes the table again, empty, as the last migration that
touched it left it (41b134c55432): the old code reads a missing row as a
cache miss.
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op
from kielikaveri.db.models import UTCDateTime

# revision identifiers, used by Alembic.
revision: str = "9d2e4b7a1c58"
down_revision: str | Sequence[str] | None = "5e1b7c3d9a42"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_table("ingest_cache")


def downgrade() -> None:
    op.create_table(
        "ingest_cache",
        sa.Column("text_hash", sa.String(), nullable=False),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("candidates", sa.JSON(), nullable=False),
        sa.Column("created_at", UTCDateTime(), nullable=False),
        sa.Column("reply_ru", sa.String(), nullable=True),
        sa.Column("needs_clarification", sa.Boolean(), nullable=True),
        sa.PrimaryKeyConstraint("text_hash"),
    )
