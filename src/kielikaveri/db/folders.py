"""Folders in the DB (plan 2026-11-20-kirjakaveri-reader, "П11"): found by
name per user, created on first use - race-free on the unique index
uq_folders_user_name, as decks.get_or_create_chapter_deck is on its own.

The folder's deck (folders.deck_id) is made on the first ➕ in one of its
texts: get_or_create_folder_deck.
"""

from __future__ import annotations

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from kielikaveri.db.models import Book, Deck, Folder

INBOX_NAME = "📥 Входящие"
BOOKS_NAME = "📚 Книги"


_ROUNDS = 10


class TextGoneError(LookupError):
    """The text was deleted while a ➕ was on its way (404)."""


def is_folder_name_duplicate_error(error: IntegrityError) -> bool:
    """A violation of uq_folders_user_name - matched on the driver's own
    message, which names the columns, never on str(error) (parameters)."""
    return "folders.user_id, folders.name" in str(error.orig)


async def find_folder(session: AsyncSession, user_id: int, name: str) -> Folder | None:
    return await session.scalar(
        select(Folder).where(Folder.user_id == user_id, Folder.name == name)
    )


async def get_or_create_folder(session: AsyncSession, user_id: int, name: str) -> Folder:
    """The user's folder by this name, made if there is none. Flushes, does
    not commit. A concurrent twin's INSERT loses in a savepoint and the
    winner's row is selected again."""
    folder = await find_folder(session, user_id, name)
    if folder is not None:
        return folder
    try:
        async with session.begin_nested():
            folder = Folder(user_id=user_id, name=name)
            session.add(folder)
    except IntegrityError as error:
        if not is_folder_name_duplicate_error(error):
            raise
        folder = await find_folder(session, user_id, name)
        if folder is None:
            raise
    return folder


async def get_or_create_folder_deck(session: AsyncSession, user_id: int, book_id: str) -> Deck:
    """The deck of the folder the book lies in now, made on first use with
    the folder's name. Flushes, does not commit.

    Read fresh: the text may have been moved since the request loaded it,
    and a new ➕ goes to the new folder's deck. A book without a folder is
    put into "📥 Входящие" first.

    Race-free without a lock: the new deck is linked by a conditional
    UPDATE (deck_id still NULL); the loser drops its deck and takes the
    winner's."""
    # Bounded: each round is a concurrent change (a move, a delete, a rival deck).
    for _round in range(_ROUNDS):
        book = await session.get(Book, book_id, populate_existing=True)
        if book is None:
            raise TextGoneError
        if book.folder_id is None:
            book.folder_id = (await get_or_create_folder(session, user_id, INBOX_NAME)).id
            await session.flush()
        folder = await session.get(Folder, book.folder_id, populate_existing=True)
        if folder is None:
            # Deleted just now: its texts went to "📥 Входящие" - read again.
            continue
        stale = folder.deck_id
        if stale is not None:
            deck = await session.get(Deck, stale)
            if deck is not None:
                return deck
        deck = Deck(user_id=user_id, name=folder.name)
        session.add(deck)
        await session.flush()
        linked = await session.execute(
            update(Folder)
            .where(
                Folder.id == folder.id,
                Folder.deck_id.is_(None) if stale is None else Folder.deck_id == stale,
            )
            .values(deck_id=deck.id)
        )
        if linked.rowcount == 1:
            return deck
        await session.delete(deck)
        await session.flush()
    raise TextGoneError
