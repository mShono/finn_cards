"""Plan И7: one reader chapter deck per chapter, even under concurrent taps.

The deck is found by decks.chapter_id (unique index), not by its name. Every
test uses a real file-backed SQLite DB so that separate sessions - like two
concurrent aiohttp handlers - really are separate connections.
The migration of chapter_id is covered by tests/test_migrations.py.
"""

import asyncio

import pytest
from conftest import copy_db
from sqlalchemy import select

from kielikaveri.db import decks
from kielikaveri.db.decks import create_deck, get_or_create_chapter_deck
from kielikaveri.db.engine import make_engine, make_session_factory
from kielikaveri.db.models import Book, BookChapter, Deck, User

USER_ID = 1


@pytest.fixture
async def make_db(db_template, tmp_path):
    engines = []

    async def _make():
        engine = make_engine(copy_db(db_template, tmp_path / "chapter_deck.db"))
        engines.append(engine)
        return make_session_factory(engine)

    yield _make
    for engine in engines:
        await engine.dispose()


async def seed(session_factory, chapters: int = 2) -> tuple[str, list[BookChapter]]:
    async with session_factory() as session:
        session.add(User(id=USER_ID))
        await session.flush()
        book = Book(
            user_id=USER_ID,
            title="Kirja",
            source_lang="ru",
            source_hash="hash",
            front_matter=[],
        )
        session.add(book)
        await session.flush()
        rows = [
            BookChapter(book_id=book.id, number=n, title=f"Глава {n}", source_paragraphs=[])
            for n in range(1, chapters + 1)
        ]
        session.add_all(rows)
        await session.commit()
    return book.id, rows


async def all_decks(session_factory) -> list[Deck]:
    async with session_factory() as session:
        return list((await session.scalars(select(Deck))).all())


async def test_concurrent_calls_create_exactly_one_deck(make_db, monkeypatch):
    session_factory = await make_db()
    _, (chapter, _) = await seed(session_factory)

    # Both callers must see "no deck" before either inserts - the race window.
    # A barrier on the first lookup of each caller guarantees the interleaving.
    barrier = asyncio.Barrier(2)
    original = decks._find_chapter_deck
    first_lookup_done: set[int] = set()
    lookups = 0

    async def lookup_at_the_barrier(session, user_id, chapter_id):
        nonlocal lookups
        lookups += 1
        result = await original(session, user_id, chapter_id)
        if id(session) not in first_lookup_done:
            first_lookup_done.add(id(session))
            assert result is None
            await barrier.wait()
        return result

    monkeypatch.setattr(decks, "_find_chapter_deck", lookup_at_the_barrier)

    async def tap() -> str:
        async with session_factory() as session:
            deck = await get_or_create_chapter_deck(session, USER_ID, chapter, "Kirja - гл.1")
            await session.commit()
            return deck.id

    first, second = await asyncio.gather(tap(), tap())

    assert first == second
    # Two misses, then the loser's re-select after its IntegrityError.
    assert lookups == 3
    rows = await all_decks(session_factory)
    assert [(d.id, d.chapter_id, d.name) for d in rows] == [(first, chapter.id, "Kirja - гл.1")]


async def test_loser_keeps_its_outer_transaction(make_db, monkeypatch):
    """The IntegrityError is contained in the savepoint: work the caller did
    earlier in the same transaction survives and commits."""
    session_factory = await make_db()
    _, (chapter, _) = await seed(session_factory)
    async with session_factory() as session:
        winner = await get_or_create_chapter_deck(session, USER_ID, chapter, "A")
        await session.commit()

    async with session_factory() as session:
        other = await create_deck(session, USER_ID, "Other")
        # Force the INSERT path as if the first lookup had missed.
        original = decks._find_chapter_deck
        calls = 0

        async def miss_once(s, user_id, chapter_id):
            nonlocal calls
            calls += 1
            return None if calls == 1 else await original(s, user_id, chapter_id)

        monkeypatch.setattr(decks, "_find_chapter_deck", miss_once)
        deck = await get_or_create_chapter_deck(session, USER_ID, chapter, "B")
        await session.commit()

    assert deck.id == winner.id and deck.name == "A"
    assert sorted(d.name for d in await all_decks(session_factory)) == ["A", "Other"]
    assert other.id in {d.id for d in await all_decks(session_factory)}


async def test_repeat_call_returns_the_same_deck(make_db):
    session_factory = await make_db()
    _, (chapter, _) = await seed(session_factory)
    async with session_factory() as session:
        first = await get_or_create_chapter_deck(session, USER_ID, chapter, "Kirja - гл.1")
        await session.commit()
    async with session_factory() as session:
        # A different label (e.g. after a book rename) does not matter.
        again = await get_or_create_chapter_deck(session, USER_ID, chapter, "Renamed - гл.1")
        await session.commit()
    assert again.id == first.id
    assert again.name == "Kirja - гл.1"
    assert len(await all_decks(session_factory)) == 1


async def test_different_chapters_get_different_decks(make_db):
    session_factory = await make_db()
    _, (one, two) = await seed(session_factory)
    async with session_factory() as session:
        a = await get_or_create_chapter_deck(session, USER_ID, one, "Kirja - гл.1")
        b = await get_or_create_chapter_deck(session, USER_ID, two, "Kirja - гл.2")
        await session.commit()
    assert a.id != b.id
    assert (a.chapter_id, b.chapter_id) == (one.id, two.id)


async def test_decks_with_the_same_name_do_not_interfere(make_db):
    session_factory = await make_db()
    _, (chapter, _) = await seed(session_factory)
    async with session_factory() as session:
        twin_one = await create_deck(session, USER_ID, "Kirja - гл.1")
        twin_two = await create_deck(session, USER_ID, "Kirja - гл.1")
        await session.commit()
    async with session_factory() as session:
        deck = await get_or_create_chapter_deck(session, USER_ID, chapter, "Kirja - гл.1")
        await session.commit()
    assert deck.id not in {twin_one.id, twin_two.id}
    assert deck.chapter_id == chapter.id
    rows = await all_decks(session_factory)
    assert len(rows) == 3
    assert sorted(d.chapter_id or "" for d in rows) == ["", "", chapter.id]
