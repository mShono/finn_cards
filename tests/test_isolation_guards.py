"""Guards the isolation audit of Р1 added (plan 2026-11-20-kirjakaveri-reader):
none was a hole on its own - each keeps a user's rows and buttons theirs even
if a caller one day skips its own check."""

import pytest
from sqlalchemy.exc import IntegrityError
from test_reader_lookup import make_book

from kielikaveri.bot.texts import PendingStore
from kielikaveri.db.decks import get_or_create_chapter_deck
from kielikaveri.db.models import BookChapter, Note, NoteKind
from kielikaveri.reader.cards import in_chapter_deck

OWNER, STRANGER = 1, 2


async def test_a_word_in_someone_elses_chapter_deck_is_not_in_mine(session_factory):
    _, chapter_id, _ = await make_book(session_factory)
    async with session_factory() as session:
        chapter = await session.get(BookChapter, chapter_id)
        deck = await get_or_create_chapter_deck(session, OWNER, chapter, "Kirja - гл.1")
        session.add(
            Note(
                id="n",
                user_id=OWNER,
                deck_id=deck.id,
                lemma="talo",
                pos="substantiivi",
                translation_ru="дом",
                example_fi="Talo on iso.",
                example_ru="Дом большой.",
                kind=NoteKind.word,
                meta={},
            )
        )
        await session.commit()

    assert await in_chapter_deck(session_factory, OWNER, chapter_id, "talo", "substantiivi")
    assert not await in_chapter_deck(session_factory, STRANGER, chapter_id, "talo", "substantiivi")


async def test_someone_elses_chapter_deck_is_never_handed_out(session_factory):
    """The chapter's deck is OWNER's: asked for STRANGER it is not returned
    (the unique chapter index refuses a second one instead)."""
    _, chapter_id, _ = await make_book(session_factory)

    async def chapter_deck(user_id: int) -> str:
        async with session_factory() as session:
            chapter = await session.get(BookChapter, chapter_id)
            deck = await get_or_create_chapter_deck(session, user_id, chapter, "Kirja - гл.1")
            await session.commit()
            return deck.id

    mine = await chapter_deck(OWNER)
    with pytest.raises(IntegrityError):
        await chapter_deck(STRANGER)
    again = await chapter_deck(OWNER)
    assert again == mine


def test_one_users_many_messages_never_push_out_anothers_buttons():
    store = PendingStore(size=3)
    mine = store.put(OWNER, "mine")
    theirs = [store.put(STRANGER, i) for i in range(10)]

    assert store.get(OWNER, mine) == "mine"
    # Their own oldest went, their newest stay.
    assert [store.get(STRANGER, key) for key in theirs] == [None] * 7 + [7, 8, 9]
    assert store.get(STRANGER, mine) is None  # and a key is still its user's only
    assert len(store) == 4
