"""db/decks.py: the default deck and the order of the deck list. The bot's
old deck screens (bot/decks.py) went in П6/К4; their logic is tested on
decks_core (tests/test_decks_core_words.py)."""

from datetime import UTC, datetime, timedelta

import pytest
from conftest import add_users
from sqlalchemy import text

from kielikaveri.db.decks import create_deck, get_or_create_default_deck, list_decks
from kielikaveri.db.engine import create_all, make_engine, make_session_factory
from kielikaveri.db.models import Deck

NOW = datetime(2026, 8, 26, 10, 0, tzinfo=UTC)


@pytest.fixture
async def session_factory(tmp_path):
    engine = make_engine(f"sqlite+aiosqlite:///{tmp_path}/test.db")
    await create_all(engine)
    session_factory = make_session_factory(engine)
    # The users the tests' rows point at (PRAGMA foreign_keys is on).
    await add_users(session_factory, 1, 2)
    yield session_factory
    await engine.dispose()


# --- db.decks ------------------------------------------------------------------------


async def test_get_or_create_default_deck_creates_one_named_общая_when_none_exist(session_factory):
    async with session_factory() as session:
        deck = await get_or_create_default_deck(session, 1)
        await session.commit()

    assert deck.name == "Общая"
    async with session_factory() as session:
        decks = await list_decks(session, 1)
    assert [d.id for d in decks] == [deck.id]


async def test_get_or_create_default_deck_returns_the_existing_first_deck(session_factory):
    async with session_factory() as session:
        deck = await create_deck(session, 1, "Первая")
        await session.commit()
        first_id = deck.id

    async with session_factory() as session:
        again = await get_or_create_default_deck(session, 1)
    assert again.id == first_id


async def _add_same_second_decks(session_factory) -> list[str]:
    """Three decks sharing one created_at second, inserted in an order that
    both their ids and their names sort against - so only a creation-order
    (rowid) tiebreaker gives back the insertion order. Returns their ids in
    insertion order.
    """
    inserted = [("deck-c", "Б"), ("deck-b", "В"), ("deck-a", "А")]
    async with session_factory() as session:
        for deck_id, name in inserted:
            session.add(Deck(id=deck_id, user_id=1, name=name, created_at=NOW))
            # One flush per deck pins the INSERT (and so rowid) order.
            await session.flush()
        # An index the ORDER BY can walk (ties then come out in its id order)
        # - without an explicit tiebreaker the result follows the query plan,
        # and this makes that dependence visible instead of luckily hidden by
        # a plain table scan that happens to go in rowid order.
        await session.execute(
            text("CREATE INDEX ix_test_decks_order ON decks (user_id, created_at, id)")
        )
        await session.commit()
    return [deck_id for deck_id, _ in inserted]


async def test_list_decks_breaks_a_created_at_tie_by_creation_order(session_factory):
    inserted_ids = await _add_same_second_decks(session_factory)

    async with session_factory() as session:
        decks = await list_decks(session, 1)

    assert [d.id for d in decks] == inserted_ids


async def test_get_or_create_default_deck_picks_the_first_created_on_a_created_at_tie(
    session_factory,
):
    inserted_ids = await _add_same_second_decks(session_factory)

    async with session_factory() as session:
        deck = await get_or_create_default_deck(session, 1)

    assert deck.id == inserted_ids[0]


async def test_list_decks_orders_by_created_at_before_creation_order(session_factory):
    # The tiebreaker only breaks ties: a deck inserted later but stamped
    # earlier still comes first.
    async with session_factory() as session:
        session.add(Deck(id="later", user_id=1, name="Новая", created_at=NOW))
        await session.flush()
        session.add(Deck(id="earlier", user_id=1, name="Старая", created_at=NOW - timedelta(1)))
        await session.commit()

    async with session_factory() as session:
        decks = await list_decks(session, 1)

    assert [d.id for d in decks] == ["earlier", "later"]
