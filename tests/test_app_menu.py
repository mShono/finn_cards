"""The bot's menu after П8/8.1 (plan 2026-11-20-kirjakaveri-reader): the
commands menu is /app, /add, /help; the persistent keyboard is «📱 Приложение |
💬 Добавить»; /app and 📱 hand out the Mini App's inline web_app button, and
the old entries (/read, /learn, /decks, /delete, the old keyboard's texts)
still answer. /add, which stays in the bot, picks and creates decks as before.
All routed through bot/main.py's real Dispatcher."""

from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.fsm.storage.base import StorageKey
from aiogram.methods import AnswerCallbackQuery, SendMessage
from aiogram.types import InlineKeyboardMarkup, ReplyKeyboardMarkup
from bot_helpers import (
    WORD_CANDIDATE,
    RecordingSession,
    make_breaker,
    make_settings,
    routed_dispatcher,
    tg_callback_update,
    tg_text_update,
)
from conftest import add_users
from sqlalchemy import select

from kielikaveri.bot.add import WORDS_NOT_SAVED_TEXT, AddStates
from kielikaveri.bot.handlers import (
    APP_BUTTON,
    APP_BUTTON_TEXT,
    APP_ENTRY_TEXT,
    DECKS_ENTRY_TEXT,
    DELETE_ENTRY_TEXT,
    LEARN_ENTRY_TEXT,
    MAIN_KEYBOARD,
    READER_NOT_CONFIGURED_TEXT,
    SEND_TEXT_HINT,
    help_,
)
from kielikaveri.bot.main import BOT_COMMANDS, MENU_TEXTS, PICKER_BREAKERS
from kielikaveri.db.decks import create_deck
from kielikaveri.db.engine import create_all, make_engine, make_session_factory
from kielikaveri.db.models import Deck, Note
from kielikaveri.ingest import ResolvedForms, TokenUsage

READER_URL = "https://reader.example/"
PICK_DATA = {"batch_id": "abc123", "candidates": [WORD_CANDIDATE]}


@pytest.fixture
async def routed(tmp_path, monkeypatch):
    engine = make_engine(f"sqlite+aiosqlite:///{tmp_path}/test.db")
    await create_all(engine)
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

    async def tap(data: str) -> list:
        return await feed(tg_callback_update(len(telegram.sent) + 1, data), READER_URL)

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
    }
    await dp.storage.set_state(key, None)
    await dp.storage.set_data(key, {})
    await engine.dispose()


def web_app_buttons(message: SendMessage) -> list[tuple[str, str]]:
    """(text, url) of each inline web_app button."""
    markup = message.reply_markup
    if not isinstance(markup, InlineKeyboardMarkup):
        return []
    return [(b.text, b.web_app.url) for row in markup.inline_keyboard for b in row if b.web_app]


def callback_data(message: SendMessage) -> list[str]:
    markup = message.reply_markup
    assert isinstance(markup, InlineKeyboardMarkup)
    return [b.callback_data for row in markup.inline_keyboard for b in row]


async def _notes(session_factory) -> list[tuple[str, str]]:
    """(lemma, deck name) of every note."""
    async with session_factory() as session:
        rows = await session.execute(select(Note.lemma, Deck.name).join(Deck))
        return sorted(tuple(row) for row in rows)


# --- the commands menu --------------------------------------------------------------


def test_bot_commands_are_app_add_help():
    assert [c.command for c in BOT_COMMANDS] == ["app", "add", "help"]
    (app,) = [c for c in BOT_COMMANDS if c.command == "app"]
    assert app.description == "📱 Приложение: тексты, учёба, колоды"


# --- the keyboard -------------------------------------------------------------------


def test_main_keyboard_is_only_the_app_and_persistent():
    # "💬 Добавить" left in П11 (Т2): any text is taken as it is
    assert [[b.text for b in row] for row in MAIN_KEYBOARD.keyboard] == [["📱 Приложение"]]
    assert MAIN_KEYBOARD.is_persistent is True
    assert MAIN_KEYBOARD.resize_keyboard is True
    # Plain text buttons: a keyboard web_app button would get no initData
    assert all(b.web_app is None for row in MAIN_KEYBOARD.keyboard for b in row)


@pytest.mark.parametrize("text", ["/start", "/help"])
async def test_start_and_help_attach_the_keyboard(routed, text):
    sent = await routed["send"](text)

    assert len(sent) == 1
    assert isinstance(sent[0].reply_markup, ReplyKeyboardMarkup)
    assert sent[0].reply_markup == MAIN_KEYBOARD


def test_menu_texts_and_picker_breakers_know_the_app_button():
    assert {"📱 Приложение", "💬 Добавить", "📚 Учить", "🗂 Колоды"} <= MENU_TEXTS
    assert {"📱 Приложение", "/app"} <= PICKER_BREAKERS
    # Browsing the decks still keeps a deck pick
    assert "🗂 Колоды" not in PICKER_BREAKERS


# --- /help --------------------------------------------------------------------------


async def test_help_describes_the_new_menu():
    message = AsyncMock()

    await help_(message)

    text = message.answer.await_args.args[0]
    assert "/app" in text
    assert "/add" in text
    assert ".txt" in text
    for gone in ("/read", "/decks", "/learn", "/delete", "/start"):
        assert gone not in text
    assert message.answer.await_args.kwargs["reply_markup"] == MAIN_KEYBOARD


# --- /app, 📱 Приложение ------------------------------------------------------------


@pytest.mark.parametrize("text", ["/app", APP_BUTTON_TEXT])
async def test_app_entry_replies_with_inline_web_app_button_to_the_reader(routed, text):
    sent = await routed["send"](text)

    assert [m.text for m in sent] == [APP_ENTRY_TEXT]
    assert web_app_buttons(sent[0]) == [(APP_BUTTON, READER_URL)]
    assert APP_BUTTON == "📱 Открыть приложение"
    routed["check"].assert_not_awaited()


@pytest.mark.parametrize("text", ["/app", APP_BUTTON_TEXT])
async def test_app_entry_without_reader_url_says_not_configured(routed, text):
    sent = await routed["send"](text, reader_url="")

    assert [m.text for m in sent] == [READER_NOT_CONFIGURED_TEXT]
    assert web_app_buttons(sent[0]) == []
    routed["check"].assert_not_awaited()


@pytest.mark.parametrize("text", ["/app", APP_BUTTON_TEXT])
async def test_app_entry_during_deck_pick_warns_and_drops_the_words(routed, text):
    await routed["set_state"](AddStates.choosing_deck, PICK_DATA)

    sent = await routed["send"](text)

    assert [m.text for m in sent] == [WORDS_NOT_SAVED_TEXT, APP_ENTRY_TEXT]
    assert await routed["get_state"]() is None
    assert await routed["get_data"]() == {}


@pytest.mark.parametrize("text", ["/app", APP_BUTTON_TEXT])
async def test_app_entry_during_new_deck_naming_warns_and_creates_no_deck(routed, text):
    await routed["set_state"](AddStates.naming_new_deck, PICK_DATA)

    sent = await routed["send"](text)

    assert [m.text for m in sent] == [WORDS_NOT_SAVED_TEXT, APP_ENTRY_TEXT]
    assert await routed["get_state"]() is None
    async with routed["session_factory"]() as session:
        assert (await session.scalars(select(Deck))).all() == []


async def test_app_button_during_a_question_drops_it_and_skips_the_llm(routed):
    await routed["set_state"](AddStates.awaiting_instruction, {"pending_text": "Haen töitä."})

    sent = await routed["send"](APP_BUTTON_TEXT)

    assert [m.text for m in sent] == [APP_ENTRY_TEXT]
    assert await routed["get_state"]() is None
    routed["check"].assert_not_awaited()


# --- the old entries still answer ---------------------------------------------------


@pytest.mark.parametrize(
    "text, reply, url",
    [
        ("/read", "Открываю читалку:", READER_URL),
        ("/learn", LEARN_ENTRY_TEXT, READER_URL + "?screen=learn"),
        ("📚 Учить", LEARN_ENTRY_TEXT, READER_URL + "?screen=learn"),
        ("/decks", DECKS_ENTRY_TEXT, READER_URL + "?screen=decks"),
        ("🗂 Колоды", DECKS_ENTRY_TEXT, READER_URL + "?screen=decks"),
        ("/delete", DELETE_ENTRY_TEXT, READER_URL + "?screen=search"),
        ("/delete hakea", DELETE_ENTRY_TEXT, READER_URL + "?screen=search&q=hakea"),
    ],
)
async def test_old_entries_answer_with_a_button_to_their_own_screen(routed, text, reply, url):
    sent = await routed["send"](text)

    assert [m.text for m in sent] == [reply]
    assert [u for _text, u in web_app_buttons(sent[0])] == [url]
    routed["check"].assert_not_awaited()


@pytest.mark.parametrize("text", ["/read", "/learn", "📚 Учить", "/decks", "🗂 Колоды", "/delete x"])
async def test_old_entries_without_reader_url_say_not_configured(routed, text):
    sent = await routed["send"](text, reader_url="")

    assert [m.text for m in sent] == [READER_NOT_CONFIGURED_TEXT]


# --- /add still picks and creates decks ---------------------------------------------


async def _two_decks(session_factory) -> str:
    """«Общая» and «Книга»; returns «Книга»'s id."""
    async with session_factory() as session:
        await create_deck(session, 1, "Общая")
        book = await create_deck(session, 1, "Книга")
        await session.commit()
        return book.id


async def test_old_add_button_hints(routed):
    sent = await routed["send"]("💬 Добавить")

    assert [m.text for m in sent] == [SEND_TEXT_HINT]


@pytest.mark.parametrize("text", ["/add hakea", "добавь hakea"])
async def test_add_saves_into_the_picked_deck(routed, text):
    book_id = await _two_decks(routed["session_factory"])

    picker = (await routed["send"](text))[-1]
    assert picker.text == "В какую колоду добавить?"
    (pick,) = [d for d in callback_data(picker) if d.endswith(f":{book_id}")]
    assert pick.startswith("adddeck:")

    sent = await routed["tap"](pick)

    assert any(isinstance(m, AnswerCallbackQuery) for m in sent)
    routed["check"].assert_awaited_once()
    assert await _notes(routed["session_factory"]) == [("hakea", "Книга")]
    assert await routed["get_state"]() is None


async def test_add_new_deck_creates_it_and_saves_the_words(routed):
    await _two_decks(routed["session_factory"])
    picker = (await routed["send"]("/add hakea"))[-1]
    (new_deck,) = [d for d in callback_data(picker) if d.startswith("addnewdeck:")]

    await routed["tap"](new_deck)
    assert await routed["get_state"]() == AddStates.naming_new_deck.state

    replies = await routed["send"]("Из книги")

    assert replies[0].text == "Колода «Из книги» создана."
    # The name went to the deck, not to the LLM
    routed["check"].assert_awaited_once()
    assert await _notes(routed["session_factory"]) == [("hakea", "Из книги")]
    assert await routed["get_state"]() is None


@pytest.mark.parametrize("text", ["/help", "🗂 Колоды", "/decks"])
async def test_browsing_during_deck_pick_keeps_the_pick_working(routed, text):
    book_id = await _two_decks(routed["session_factory"])
    picker = (await routed["send"]("добавь hakea"))[-1]

    sent = await routed["send"](text)

    assert WORDS_NOT_SAVED_TEXT not in [m.text for m in sent]
    (pick,) = [d for d in callback_data(picker) if d.endswith(f":{book_id}")]
    await routed["tap"](pick)

    assert await _notes(routed["session_factory"]) == [("hakea", "Книга")]
