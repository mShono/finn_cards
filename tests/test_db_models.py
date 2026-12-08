from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest
from conftest import copy_db
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, StatementError

from kielikaveri.db.engine import make_engine, make_session_factory
from kielikaveri.db.models import (
    Card,
    CardState,
    CardType,
    Deck,
    Note,
    NoteKind,
    Review,
    User,
    is_note_duplicate_error,
)


@pytest.fixture
async def session_factory(db_template, tmp_path):
    engine = make_engine(copy_db(db_template, tmp_path / "test.db"))
    yield make_session_factory(engine)
    await engine.dispose()


async def test_roundtrip_user_note_card_review(session_factory):
    due = datetime(2026, 9, 1, 6, 0, tzinfo=UTC)

    async with session_factory() as session:
        session.add(User(id=1))
        await session.flush()
        session.add(
            Note(
                id="note-1",
                user_id=1,
                lemma="hakea",
                pos="verbi",
                translation_ru="искать",
                example_fi="Haen töitä.",
                example_ru="Я ищу работу.",
                kind=NoteKind.word,
                meta={"forms_source": "fst", "forms_verified": True, "origin": "error"},
            )
        )
        session.add(
            Card(
                id="card-1",
                note_id="note-1",
                user_id=1,
                type=CardType.recognition,
                state=CardState.learning,
                due=due,
            )
        )
        # Review has no relationship() to Card, so the unit of work wouldn't
        # order its INSERT after the card's.
        await session.flush()
        session.add(Review(card_id="card-1", user_id=1, rating=3))
        await session.commit()

    async with session_factory() as session:
        note = await session.get(Note, "note-1")
        assert note.lemma == "hakea"
        assert note.kind == NoteKind.word
        assert note.meta["forms_source"] == "fst"

        card = await session.get(Card, "card-1")
        assert card.note_id == "note-1"
        assert card.due == due

        reviews = (await session.scalars(select(Review).where(Review.card_id == "card-1"))).all()
        assert len(reviews) == 1
        assert reviews[0].rating == 3


async def test_note_without_pos_is_allowed(session_factory):
    async with session_factory() as session:
        session.add(User(id=2))
        await session.flush()
        session.add(
            Note(
                id="note-2",
                user_id=2,
                lemma="hakea + partitiivi",
                pos=None,
                translation_ru="искать + партитив",
                example_fi="Haen töitä.",
                example_ru="Я ищу работу.",
                kind=NoteKind.pattern,
                meta={"forms_source": "fst", "forms_verified": True, "origin": "text"},
            )
        )
        await session.commit()

    async with session_factory() as session:
        note = await session.get(Note, "note-2")
        assert note.pos is None
        assert note.kind == NoteKind.pattern


# --- UTCDateTime ---------------------------------------------------------------
#
# The contract is "aware in, aware UTC out". A naive datetime has no instant
# - .timestamp() would read it as the *server's* local time and store a due
# date shifted by the VPS's offset - so it is refused rather than guessed.


async def _seed_note(session) -> None:
    session.add(User(id=1))
    await session.flush()
    session.add(
        Note(
            id="note-1",
            user_id=1,
            lemma="hakea",
            translation_ru="искать",
            example_fi="Haen töitä.",
            example_ru="Я ищу работу.",
            kind=NoteKind.word,
            meta={},
        )
    )
    await session.flush()


async def test_a_naive_datetime_is_refused_rather_than_read_as_local_time(session_factory):
    async with session_factory() as session:
        await _seed_note(session)
        session.add(
            Card(
                id="card-1",
                note_id="note-1",
                user_id=1,
                type=CardType.recognition,
                due=datetime(2026, 9, 1, 6, 0),  # noqa: DTZ001 - naive on purpose
            )
        )
        with pytest.raises(StatementError, match="timezone-aware"):
            await session.flush()


async def test_an_aware_non_utc_datetime_is_stored_as_the_same_instant(session_factory):
    due = datetime(2026, 9, 1, 9, 0, tzinfo=ZoneInfo("Europe/Helsinki"))
    async with session_factory() as session:
        await _seed_note(session)
        session.add(
            Card(id="card-1", note_id="note-1", user_id=1, type=CardType.recognition, due=due)
        )
        await session.commit()

    async with session_factory() as session:
        card = await session.get(Card, "card-1")
    assert card.due == datetime(2026, 9, 1, 6, 0, tzinfo=UTC)
    assert card.due.tzinfo is UTC


# --- (user, deck, lemma, pos) uniqueness -----------------------------------
#
# The DB's half of the dedup contract /add enforces in Python
# (ingest.existing_note_keys): one note per word per deck, the same word
# allowed in another deck. A concurrency test belongs in its own task; these
# pin the constraint itself.


def make_note(note_id: str, user_id: int, lemma: str, pos: str | None, deck_id: str | None) -> Note:
    return Note(
        id=note_id,
        user_id=user_id,
        lemma=lemma,
        pos=pos,
        translation_ru="искать",
        example_fi="Haen töitä.",
        example_ru="Я ищу работу.",
        kind=NoteKind.word if pos is not None else NoteKind.pattern,
        deck_id=deck_id,
        meta={},
    )


DECKS = {"a": (1, "deck-a"), "b": (1, "deck-b"), "c": (2, "deck-c")}


async def insert_pair(session_factory, first: tuple, second: tuple) -> None:
    """Two notes, (user, lemma, pos, deck key or None) each, committed one
    after the other; the second commit is the one the index may refuse."""
    async with session_factory() as session:
        session.add_all([User(id=1), User(id=2)])
        await session.flush()
        for user_id, deck_id in DECKS.values():
            session.add(Deck(id=deck_id, user_id=user_id, name=deck_id))
        await session.commit()
    for note_id, (user_id, lemma, pos, deck) in (("n1", first), ("n2", second)):
        async with session_factory() as session:
            session.add(make_note(note_id, user_id, lemma, pos, deck and DECKS[deck][1]))
            await session.commit()


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ((1, "hakea", "verbi", "a"), (1, "hakea", "verbi", "b")),
        ((1, "hakea", "verbi", "a"), (2, "hakea", "verbi", "c")),
        # Homonyms across parts of speech stay distinct notes - pos is part
        # of the key exactly for this (ingest.canonical_key).
        ((1, "kuusi", "substantiivi", "a"), (1, "kuusi", "numeraali", "a")),
        ((1, "hakea", "verbi", "a"), (1, "hakea", None, "a")),
        ((1, "hakea", "verbi", None), (1, "hakea", "verbi", "a")),
    ],
    ids=["two-decks", "two-users", "other-pos", "word-and-pattern", "deckless-and-deck"],
)
async def test_the_same_lemma_under_another_key_is_allowed(session_factory, first, second):
    await insert_pair(session_factory, first, second)

    async with session_factory() as session:
        assert len((await session.scalars(select(Note))).all()) == 2


@pytest.mark.parametrize(
    "note",
    [
        (1, "hakea", "verbi", "a"),
        # kind="pattern" has no pos, and SQLite counts NULLs as distinct in a
        # unique index - so the index coalesces NULL, or patterns would be
        # the one thing free to duplicate.
        (1, "hakea + partitiivi", None, "a"),
        # import_cards.py leaves deck_id NULL, as do rows predating decks -
        # the same COALESCE reason.
        (1, "hakea", "verbi", None),
    ],
    ids=["same-key", "two-patterns-null-pos", "two-deckless"],
)
async def test_a_second_note_with_the_same_key_is_refused(session_factory, note):
    with pytest.raises(IntegrityError) as caught:
        await insert_pair(session_factory, note, note)

    assert is_note_duplicate_error(caught.value)


async def test_is_note_duplicate_error_rejects_an_unrelated_integrity_error(session_factory):
    # A save losing the race (cards_save.store_note) must not swallow a NOT NULL miss or a
    # broken FK as "already added".
    async with session_factory() as session:
        session.add(User(id=1))
        await session.commit()

    async with session_factory() as session:
        session.add(make_note("n1", 1, None, "verbi", None))
        with pytest.raises(IntegrityError) as caught:
            await session.commit()
    assert not is_note_duplicate_error(caught.value)
