"""add folders, books.kind and books.folder_id

Revision ID: 5e1b7c3d9a42
Revises: 3f9a6c2e8b15
Create Date: 2026-12-04 12:00:00.000000

Plan 2026-11-20-kirjakaveri-reader, "П11" (Т1): texts are books of
kind "text" (Finnish, never translated), and books and texts lie in
folders. Every existing book becomes kind "book" and goes into a
"📚 Книги" folder made here for each user who has books (decided
04.12.2026). "📥 Входящие" is made by the app on first use.

books.source_lang is a plain string already: "fi" needs no change.

The downgrade keeps every book, text and deck: it drops the folders (a
folder's deck stays an ordinary deck, the deck's row is not touched) and
the two columns. Texts left behind are books with source_lang "fi" and
every chapter done - the old code never queues a done chapter. A second
upgrade makes them texts again (source_lang "fi"), without a folder.
"""

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

import sqlalchemy as sa

from alembic import op
from kielikaveri.db.models import UTCDateTime

# revision identifiers, used by Alembic.
revision: str = "5e1b7c3d9a42"
down_revision: str | Sequence[str] | None = "3f9a6c2e8b15"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

BOOKS_FOLDER = "📚 Книги"


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "folders",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("deck_id", sa.String(), nullable=True),
        sa.Column("created_at", UTCDateTime(), nullable=False),
        sa.ForeignKeyConstraint(
            ["deck_id"], ["decks.id"], name="fk_folders_deck_id_decks", ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("folders", schema=None) as batch_op:
        batch_op.create_index("uq_folders_user_name", ["user_id", "name"], unique=True)

    with op.batch_alter_table("books", schema=None) as batch_op:
        batch_op.add_column(sa.Column("kind", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("folder_id", sa.String(), nullable=True))

    conn = op.get_bind()
    # A Finnish row can only be a text left by an earlier downgrade: it is a
    # text again, and gets no folder here - the app's folder list puts a
    # text without one into "📥 Входящие" (texts_core.place_orphans).
    conn.execute(sa.text("UPDATE books SET kind = 'text' WHERE source_lang = 'fi'"))
    conn.execute(sa.text("UPDATE books SET kind = 'book' WHERE kind IS NULL"))
    now = int(datetime.now(UTC).timestamp())
    user_ids = conn.execute(
        sa.text("SELECT DISTINCT user_id FROM books WHERE kind = 'book' ORDER BY user_id")
    ).all()
    for (user_id,) in user_ids:
        folder_id = str(uuid.uuid4())
        conn.execute(
            sa.text(
                "INSERT INTO folders (id, user_id, name, deck_id, created_at) "
                "VALUES (:id, :user_id, :name, NULL, :created_at)"
            ),
            {"id": folder_id, "user_id": user_id, "name": BOOKS_FOLDER, "created_at": now},
        )
        conn.execute(
            sa.text(
                "UPDATE books SET folder_id = :folder_id WHERE user_id = :user_id AND kind = 'book'"
            ),
            {"folder_id": folder_id, "user_id": user_id},
        )

    with op.batch_alter_table("books", schema=None) as batch_op:
        batch_op.alter_column("kind", existing_type=sa.String(), nullable=False)
        batch_op.create_foreign_key("fk_books_folder_id_folders", "folders", ["folder_id"], ["id"])
        batch_op.create_index("ix_books_folder_id", ["folder_id"], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    with op.batch_alter_table("books", schema=None) as batch_op:
        batch_op.drop_index("ix_books_folder_id")
        batch_op.drop_constraint("fk_books_folder_id_folders", type_="foreignkey")
        batch_op.drop_column("folder_id")
        batch_op.drop_column("kind")
    with op.batch_alter_table("folders", schema=None) as batch_op:
        batch_op.drop_index("uq_folders_user_name")
    op.drop_table("folders")
