"""/add's deck pick and naming meet the menu's entries (plan
2026-11-20-kirjakaveri-reader, П5, П6/К3): 🗂 Колоды, /decks, /read, /learn and
the old deck buttons while /add waits - and /add still picks and creates decks
as before. Only /add is left here: it goes with /add in Т5. The entries
themselves are in tests/test_app_menu.py. All routed through bot/main.py's
real Dispatcher."""

from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.fsm.storage.base import StorageKey
from aiogram.methods import AnswerCallbackQuery, SendMessage
from aiogram.types import InlineKeyboardMarkup
from bot_helpers import (
    WORD_CANDIDATE,
    RecordingSession,
    make_breaker,
    make_settings,
    routed_dispatcher,
    tg_callback_update,
    tg_text_update,
)
from conftest import add_users, copy_db
from sqlalchemy import select

from kielikaveri.bot.add import NEW_DECK_PROMPT, WORDS_NOT_SAVED_TEXT, AddStates
from kielikaveri.bot.handlers import (
    DECKS_ENTRY_TEXT,
    DECKS_MOVED_TEXT,
    LEARN_ENTRY_TEXT,
)
from kielikaveri.db.decks import create_deck
from kielikaveri.db.engine import make_engine, make_session_factory
from kielikaveri.db.models import Deck, Note
from kielikaveri.ingest import ResolvedForms, TokenUsage

READER_URL = "https://reader.example/"
PICK_DATA = {"batch_id": "abc123", "candidates": [WORD_CANDIDATE]}


@pytest.fixture
async def routed(db_template, tmp_path, monkeypatch):
    engine = make_engine(copy_db(db_template, tmp_path / "test.db"))
    session_factory = make_session_factory(engine)
    await add_users(session_factory, 1)

    # /add's LLM turn and its forms lookup - never a real call
    check = AsyncMock(return_value=("Нашла слово.", False, [WORD_CANDIDATE], TokenUsage(1, 1, 2)))
    monkeypatch.setattr("kielikaveri.bot.add.check_and_suggest", check)
    forms = AsyncMock(return_value=(ResolvedForms({}, "fst", True), None))
    monkeypatch.setattr("kielikaveri.bot.add.resolve_note_forms", forms)

    dp = routed_dispatcher()
    telegram = RecordingSession()
    bot = Bot(token="42:TEST", session=telegram)
    key = StorageKey(bot_id=bot.id, chat_id=1, user_id=1)
    # The Dispatcher (and its storage) is shared across tests
    await dp.storage.set_state(key, None)
    await dp.storage.set_data(key, {})

    async def feed(update, reader_url: str) -> list:
        since = len(telegram.sent)
        await dp.feed_update(
            bot,
            update,
            session_factory=session_factory,
            settings=make_settings(reader_url=reader_url),
            breaker=make_breaker(),
        )
        return telegram.sent[since:]

    async def send(text: str, reader_url: str = READER_URL) -> list[SendMessage]:
        sent = await feed(tg_text_update(len(telegram.sent) + 1, text), reader_url)
        return [m for m in sent if isinstance(m, SendMessage)]

    async def tap(data: str, reader_url: str = READER_URL) -> list:
        return await feed(tg_callback_update(len(telegram.sent) + 1, data), reader_url)

    async def set_state(state, data: dict | None = None) -> None:
        await dp.storage.set_state(key, state)
        await dp.storage.set_data(key, data or {})

    yield {
        "session_factory": session_factory,
        "check": check,
        "send": send,
        "tap": tap,
        "set_state": set_state,
        "get_state": lambda: dp.storage.get_state(key),
        "get_data": lambda: dp.storage.get_data(key),
        "storage": dp.storage,
        "key": key,
    }
    await dp.storage.set_state(key, None)
    await dp.storage.set_data(key, {})
    await engine.dispose()


def web_app_urls(message: SendMessage) -> list[str]:
    markup = message.reply_markup
    if not isinstance(markup, InlineKeyboardMarkup):
        return []
    return [b.web_app.url for row in markup.inline_keyboard for b in row if b.web_app]


def callback_data(message: SendMessage) -> list[str]:
    markup = message.reply_markup
    assert isinstance(markup, InlineKeyboardMarkup)
    return [b.callback_data for row in markup.inline_keyboard for b in row]


async def _notes(session_factory) -> list[tuple[str, str]]:
    """(lemma, deck name) of every note."""
    async with session_factory() as session:
        rows = await session.execute(select(Note.lemma, Deck.name).join(Deck))
        return sorted(tuple(row) for row in rows)


# --- old deck buttons during a deck pick ------------------------------------------


@pytest.mark.parametrize("data", ["noteeditcancel", "decks:list", "delnote:cancel"])
async def test_old_decks_button_leaves_a_deck_pick_alone(routed, data):
    await routed["set_state"](AddStates.choosing_deck, PICK_DATA)

    await routed["tap"](data)

    assert await routed["get_state"]() == AddStates.choosing_deck.state
    assert await routed["get_data"]() == PICK_DATA


@pytest.mark.parametrize("data", ["adddeck:abc123:d1", "addnewdeck:abc123"])
async def test_add_picker_buttons_are_not_taken_for_old_deck_buttons(routed, data):
    # No pick in progress: bot/add.py's stray handler answers, not old_decks_button
    sent = await routed["tap"](data)

    assert [type(m) for m in sent] == [AnswerCallbackQuery]
    assert sent[0].text != DECKS_MOVED_TEXT
    assert "неактуальна" in sent[0].text


# --- /add still picks and creates decks ---------------------------------------------


async def _two_decks(session_factory) -> str:
    """«Общая» and «Книга»; returns «Книга»'s id."""
    async with session_factory() as session:
        await create_deck(session, 1, "Общая")
        book = await create_deck(session, 1, "Книга")
        await session.commit()
        return book.id


async def test_add_saves_into_the_picked_deck(routed):
    book_id = await _two_decks(routed["session_factory"])

    replies = await routed["send"]("/add hakea")
    picker = replies[-1]
    assert picker.text == "В какую колоду добавить?"
    (pick,) = [d for d in callback_data(picker) if d.endswith(f":{book_id}")]
    assert pick.startswith("adddeck:")

    await routed["tap"](pick)

    routed["check"].assert_awaited_once()
    assert await _notes(routed["session_factory"]) == [("hakea", "Книга")]
    assert await routed["get_state"]() is None


async def test_add_new_deck_creates_it_and_saves_the_words(routed):
    await _two_decks(routed["session_factory"])
    picker = (await routed["send"]("добавь hakea"))[-1]
    (new_deck,) = [d for d in callback_data(picker) if d.startswith("addnewdeck:")]

    sent = await routed["tap"](new_deck)
    assert [m.text for m in sent if isinstance(m, SendMessage)] == [NEW_DECK_PROMPT]
    assert await routed["get_state"]() == AddStates.naming_new_deck.state

    replies = await routed["send"]("Из книги")

    assert replies[0].text == "Колода «Из книги» создана."
    # The name went to the deck, not to the LLM
    routed["check"].assert_awaited_once()
    assert await _notes(routed["session_factory"]) == [("hakea", "Из книги")]
    assert await routed["get_state"]() is None


@pytest.mark.parametrize("text", ["🗂 Колоды", "/decks"])
async def test_decks_entry_during_deck_pick_keeps_the_pick_working(routed, text):
    book_id = await _two_decks(routed["session_factory"])
    picker = (await routed["send"]("добавь hakea"))[-1]
    data_before = await routed["get_data"]()

    sent = await routed["send"](text)

    # Just the button - no warning, the words are still there
    assert [m.text for m in sent] == [DECKS_ENTRY_TEXT]
    assert web_app_urls(sent[0]) == [READER_URL + "?screen=decks"]
    assert await routed["get_state"]() == AddStates.choosing_deck.state
    assert await routed["get_data"]() == data_before

    (pick,) = [d for d in callback_data(picker) if d.endswith(f":{book_id}")]
    await routed["tap"](pick)

    assert await _notes(routed["session_factory"]) == [("hakea", "Книга")]


async def test_decks_entry_during_deck_pick_then_new_deck_still_works(routed):
    await _two_decks(routed["session_factory"])
    picker = (await routed["send"]("добавь hakea"))[-1]
    await routed["send"]("🗂 Колоды")
    (new_deck,) = [d for d in callback_data(picker) if d.startswith("addnewdeck:")]

    await routed["tap"](new_deck)
    await routed["send"]("Из книги")

    assert await _notes(routed["session_factory"]) == [("hakea", "Из книги")]


async def test_decks_entry_during_new_deck_naming_warns_and_drops_it(routed):
    # As before К3: the name prompt is an input state, so the menu button is
    # navigation - InputEscapeMiddleware drops it, after the warning.
    await routed["set_state"](AddStates.naming_new_deck, PICK_DATA)

    sent = await routed["send"]("🗂 Колоды")

    assert [m.text for m in sent] == [WORDS_NOT_SAVED_TEXT, DECKS_ENTRY_TEXT]
    assert web_app_urls(sent[1]) == [READER_URL + "?screen=decks"]
    assert await routed["get_state"]() is None
    async with routed["session_factory"]() as session:
        assert (await session.scalars(select(Deck))).all() == []


# --- /read and /learn during /add (from tests/test_reader_entry.py) -------------


async def test_read_escapes_deck_naming(routed):
    await routed["storage"].set_state(routed["key"], AddStates.naming_new_deck)

    sent = await routed["send"]("/read")

    assert await routed["storage"].get_state(routed["key"]) is None
    # Reached its handler, not taken as the new deck's name
    assert web_app_urls(sent[-1]) == [READER_URL]


async def test_learn_entry_during_deck_pick_warns_and_drops_the_words(routed):
    # PICKER_BREAKERS still lists 📚/learn: the warning must stay true
    await routed["storage"].set_state(routed["key"], AddStates.choosing_deck)
    await routed["storage"].set_data(routed["key"], {"batch_id": "b", "candidates": [{}]})

    sent = await routed["send"]("/learn")

    assert [m.text for m in sent] == [WORDS_NOT_SAVED_TEXT, LEARN_ENTRY_TEXT]
    assert await routed["storage"].get_state(routed["key"]) is None
    assert await routed["storage"].get_data(routed["key"]) == {}
