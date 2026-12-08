import json

import jsonschema
import pytest
from conftest import copy_db
from sqlalchemy import select

from kielikaveri.db.decks import create_deck
from kielikaveri.db.engine import make_engine, make_session_factory
from kielikaveri.db.models import Note, User
from kielikaveri.import_cards import DEFAULT_CARDS_DIR, import_notes, note_id_for


@pytest.fixture
async def session_factory(db_template, tmp_path):
    engine = make_engine(copy_db(db_template, tmp_path / "test.db"))
    yield make_session_factory(engine)
    await engine.dispose()


async def test_import_gives_each_user_their_own_notes(session_factory):
    first_user_imported = await import_notes(
        session_factory, user_id=1, cards_dir=DEFAULT_CARDS_DIR
    )
    second_user_imported = await import_notes(
        session_factory, user_id=2, cards_dir=DEFAULT_CARDS_DIR
    )

    assert len(first_user_imported) == len(second_user_imported) == 3
    async with session_factory() as session:
        notes = (await session.scalars(select(Note))).all()
    by_user = {user_id: [n for n in notes if n.user_id == user_id] for user_id in (1, 2)}
    for user_notes in by_user.values():
        assert {n.lemma for n in user_notes} == {"hakea", "hammas", "pitää"}
    # Separate rows, not user 1's notes reassigned or shared.
    assert not {n.id for n in by_user[1]} & {n.id for n in by_user[2]}


async def test_import_does_not_clash_with_the_same_word_already_in_a_deck(session_factory):
    # import_notes leaves deck_id NULL, so its rows sit in their own slot of
    # the (user, deck, lemma, pos) key - an imported "hakea" and a /add-ed
    # "hakea" in a real deck are two different notes, not a constraint breach.
    async with session_factory() as session:
        session.add(User(id=1))
        await session.flush()
        deck = await create_deck(session, 1, "Общая")
        session.add(
            Note(
                id="added-hakea",
                user_id=1,
                lemma="hakea",
                pos="verbi",
                translation_ru="искать",
                example_fi="x",
                example_ru="y",
                kind="word",
                deck_id=deck.id,
                meta={},
            )
        )
        await session.commit()

    imported = await import_notes(session_factory, user_id=1, cards_dir=DEFAULT_CARDS_DIR)

    assert len(imported) == 3
    async with session_factory() as session:
        hakeas = (await session.scalars(select(Note).where(Note.lemma == "hakea"))).all()
    assert {n.deck_id for n in hakeas} == {deck.id, None}


@pytest.mark.parametrize("earlier_import", [True, False], ids=["existing-note", "same-run"])
async def test_import_refuses_a_second_deckless_note_for_the_same_word(
    session_factory, tmp_path, earlier_import
):
    """A file duplicating a deckless note already imported, or two files
    for one word in one run: refused, and the run imports nothing (one
    commit at the end)."""
    if earlier_import:
        await import_notes(session_factory, user_id=1, cards_dir=DEFAULT_CARDS_DIR)
    payload = json.loads((DEFAULT_CARDS_DIR / "hakea.json").read_text())
    cards_dir = tmp_path / "again"
    cards_dir.mkdir()
    (cards_dir / "b.json").write_text(json.dumps({**payload, "id": "a-different-id"}))
    if not earlier_import:
        (cards_dir / "a.json").write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="already has a deckless note"):
        await import_notes(session_factory, user_id=1, cards_dir=cards_dir)

    async with session_factory() as session:
        notes = (await session.scalars(select(Note))).all()
    assert len(notes) == (3 if earlier_import else 0)


async def test_invalid_note_is_rejected(session_factory, tmp_path):
    bad_dir = tmp_path / "bad_cards"
    bad_dir.mkdir()
    (bad_dir / "broken.json").write_text(json.dumps({"lemma": "no id or required fields"}))

    with pytest.raises(jsonschema.ValidationError):
        await import_notes(session_factory, user_id=1, cards_dir=bad_dir)


async def test_reimporting_is_idempotent_per_user(session_factory):
    await import_notes(session_factory, user_id=1, cards_dir=DEFAULT_CARDS_DIR)
    await import_notes(session_factory, user_id=2, cards_dir=DEFAULT_CARDS_DIR)

    assert await import_notes(session_factory, user_id=1, cards_dir=DEFAULT_CARDS_DIR) == []
    assert await import_notes(session_factory, user_id=2, cards_dir=DEFAULT_CARDS_DIR) == []
    async with session_factory() as session:
        notes = (await session.scalars(select(Note))).all()
    assert sorted(n.user_id for n in notes) == [1, 1, 1, 2, 2, 2]


async def test_a_legacy_raw_file_id_row_is_skipped_for_its_user_only(session_factory):
    # Imports before per-user ids stored the file's id verbatim - a prod DB
    # still has those rows, and re-running the import must not duplicate
    # them. Another user still gets their own note, and the legacy row is
    # left as it was.
    payload = json.loads((DEFAULT_CARDS_DIR / "hakea.json").read_text())
    async with session_factory() as session:
        session.add(User(id=1))
        await session.flush()
        deck = await create_deck(session, 1, "Общая")
        session.add(
            Note(
                id=payload["id"],
                user_id=1,
                lemma="hakea",
                pos="verbi",
                translation_ru=payload["translation_ru"],
                example_fi=payload["example_fi"],
                example_ru=payload["example_ru"],
                kind="word",
                # Moved into a deck since - the deckless clash check would
                # not see it, only the id lookup does.
                deck_id=deck.id,
                meta=payload["meta"],
            )
        )
        await session.commit()

    mine = await import_notes(session_factory, user_id=1, cards_dir=DEFAULT_CARDS_DIR)
    theirs = await import_notes(session_factory, user_id=2, cards_dir=DEFAULT_CARDS_DIR)

    assert len(mine) == 2
    assert note_id_for(1, payload["id"]) not in mine
    assert note_id_for(2, payload["id"]) in theirs
    async with session_factory() as session:
        hakeas = (await session.scalars(select(Note).where(Note.lemma == "hakea"))).all()
    assert sorted((n.id, n.user_id) for n in hakeas) == sorted(
        [(payload["id"], 1), (note_id_for(2, payload["id"]), 2)]
    )
