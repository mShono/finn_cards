"""The bot's menu and its ways into the Mini App (plan 2026-11-20-kirjakaveri-
reader, П5, П6/К3, П8/8.1, П11): the commands menu is /app and /help; the
persistent keyboard is «📱 Приложение» alone; /app and 📱 hand out the Mini
App's inline web_app button, the old entries (/read, /learn, 📚, /decks, 🗂,
/delete) a button to their own screen, old inline buttons in the chat history
and the old keyboard's «💬 Добавить» are answered, an unknown command (/add
since Т5 among them) gets an answer. All routed through bot/main.py's real
Dispatcher."""

import subprocess
import sys
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import pytest
from aiogram import Bot
from aiogram.methods import AnswerCallbackQuery, SendMessage
from aiogram.types import InlineKeyboardMarkup, MenuButtonCommands, ReplyKeyboardMarkup
from bot_helpers import (
    RecordingSession,
    make_breaker,
    make_settings,
    routed_dispatcher,
    tg_callback_update,
    tg_text_update,
)
from conftest import add_users, copy_db
from reader_helpers import FakeOpenAI
from sqlalchemy import select

from kielikaveri.bot.handlers import (
    APP_BUTTON,
    APP_BUTTON_TEXT,
    APP_ENTRY_TEXT,
    DECKS_ENTRY_TEXT,
    DECKS_MOVED_TEXT,
    DELETE_ENTRY_TEXT,
    HELP_TEXT,
    LEARN_ENTRY_TEXT,
    LEARN_MOVED_TEXT,
    MAIN_KEYBOARD,
    OLD_PICKER_TEXT,
    READER_NOT_CONFIGURED_TEXT,
    START_TEXT,
    UNKNOWN_COMMAND_TEXT,
    help_,
    with_query_param,
)
from kielikaveri.bot.main import BOT_COMMANDS, set_up_menu
from kielikaveri.db.decks import create_deck
from kielikaveri.db.engine import make_engine, make_session_factory
from kielikaveri.db.models import Deck, Note, NoteKind

READER_URL = "https://reader.example/"


@pytest.fixture
async def routed(db_template, tmp_path, monkeypatch):
    engine = make_engine(copy_db(db_template, tmp_path / "test.db"))
    session_factory = make_session_factory(engine)
    await add_users(session_factory, 1)
    # Any model call fails the test (a menu text taken for an instruction):
    # never a real one.
    fake = FakeOpenAI({})
    for module in ("instructions", "texts"):
        monkeypatch.setattr(f"kielikaveri.bot.{module}.make_client", lambda *a, **k: fake)

    dp = routed_dispatcher()
    telegram = RecordingSession()
    bot = Bot(token="42:TEST", session=telegram)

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

    yield {
        "session_factory": session_factory,
        "openai": fake,
        "send": send,
        "tap": tap,
    }
    await engine.dispose()


def web_app_buttons(message: SendMessage) -> list[tuple[str, str]]:
    """(text, url) of each inline web_app button."""
    markup = message.reply_markup
    if not isinstance(markup, InlineKeyboardMarkup):
        return []
    return [(b.text, b.web_app.url) for row in markup.inline_keyboard for b in row if b.web_app]


async def _notes(session_factory) -> list[tuple[str, str]]:
    """(lemma, deck name) of every note."""
    async with session_factory() as session:
        rows = await session.execute(select(Note.lemma, Deck.name).join(Deck))
        return sorted(tuple(row) for row in rows)


# --- the commands menu --------------------------------------------------------------


def test_bot_commands_are_app_and_help():
    # /add left in П11 (Т5)
    assert [c.command for c in BOT_COMMANDS] == ["app", "help"]
    (app,) = [c for c in BOT_COMMANDS if c.command == "app"]
    assert app.description == "📱 Приложение: тексты, учёба, колоды"


async def test_startup_sets_commands_menu_button():
    bot = AsyncMock()

    await set_up_menu(bot)

    bot.set_my_commands.assert_awaited_once_with(BOT_COMMANDS)
    bot.set_chat_menu_button.assert_awaited_once()
    menu_button = bot.set_chat_menu_button.await_args.kwargs["menu_button"]
    assert isinstance(menu_button, MenuButtonCommands)


@pytest.mark.slow
def test_no_learn_decks_or_edit_router_is_in_the_dispatcher():
    # A fresh process: the shared test Dispatcher can't be rebuilt (aiogram
    # attaches a router once). Learning and decks live in the Mini App.
    script = (
        "from kielikaveri.bot.main import build_dispatcher\n"
        "dp = build_dispatcher({1})\n"
        "names = [r.name for r in dp.sub_routers]\n"
        "assert not {'learn', 'decks', 'edit'} & set(names), names\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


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


async def test_start_tells_a_new_user_what_to_send_and_where_the_app_is(routed):
    """Р1: the first message a new user gets - finnish text, a word, a photo
    or a .txt, Russian as a request; the app's button; /help for the rest."""
    [sent] = await routed["send"]("/start")

    assert sent.text == START_TEXT
    for part in ("текст на финском", "до 5 слов", "фото", ".txt", "по-русски", "📱", "/help"):
        assert part in START_TEXT, part
    assert len(START_TEXT) < len(HELP_TEXT)  # short: the whole list is /help


# --- /help --------------------------------------------------------------------------


async def test_help_describes_the_new_menu():
    message = AsyncMock()

    await help_(message)

    text = message.answer.await_args.args[0]
    assert "/app" in text
    assert "/add" not in text
    assert ".txt" in text
    for gone in ("/read", "/decks", "/learn", "/delete", "/start"):
        assert gone not in text
    assert message.answer.await_args.kwargs["reply_markup"] == MAIN_KEYBOARD


# --- /app, 📱 and the old entries: a button to their own screen ---------------------

LEARN_URL = READER_URL + "?screen=learn"
DECKS_URL = READER_URL + "?screen=decks"
SEARCH_URL = READER_URL + "?screen=search"


@pytest.mark.parametrize(
    "text, reply, button",
    [
        ("/app", APP_ENTRY_TEXT, (APP_BUTTON, READER_URL)),
        (APP_BUTTON_TEXT, APP_ENTRY_TEXT, (APP_BUTTON, READER_URL)),
        ("/read", "Открываю читалку:", ("📖 Открыть читалку", READER_URL)),
        ("/learn", LEARN_ENTRY_TEXT, ("📚 Учить", LEARN_URL)),
        ("/decks", DECKS_ENTRY_TEXT, ("🗂 Колоды", DECKS_URL)),
        ("/delete", DELETE_ENTRY_TEXT, ("🔎 Найти слово", SEARCH_URL)),
        ("/delete hakea", DELETE_ENTRY_TEXT, ("🔎 Найти слово", SEARCH_URL + "&q=hakea")),
    ],
)
async def test_entries_answer_with_an_inline_web_app_button_to_their_screen(
    routed, text, reply, button
):
    sent = await routed["send"](text)

    assert [m.text for m in sent] == [reply]
    assert web_app_buttons(sent[0]) == [button]
    assert routed["openai"].requests == []


# One per handler.
@pytest.mark.parametrize("text", ["/app", "/read", "/learn", "/decks", "/delete x"])
async def test_entries_without_reader_url_say_not_configured(routed, text):
    sent = await routed["send"](text, reader_url="")

    assert [m.text for m in sent] == [READER_NOT_CONFIGURED_TEXT]
    assert web_app_buttons(sent[0]) == []
    assert routed["openai"].requests == []


@pytest.mark.parametrize(
    "text, q",
    [
        ("/delete äiti", "äiti"),
        ("/delete  hyvää päivää ", "hyvää päivää"),
        ("/delete a&screen=books#x", "a&screen=books#x"),
    ],
)
async def test_typed_delete_url_encodes_the_word(routed, text, q):
    sent = await routed["send"](text)

    ((_button, url),) = web_app_buttons(sent[0])
    parts = urlsplit(url)
    assert parts.fragment == ""
    assert parse_qs(parts.query) == {"screen": ["search"], "q": [q]}
    assert " " not in url and "ä" not in url


async def test_learn_entry_url_keeps_a_query_already_in_reader_url(routed):
    sent = await routed["send"]("/learn", reader_url="https://reader.example/?v=2")

    ((_button, url),) = web_app_buttons(sent[0])
    assert parse_qs(urlsplit(url).query) == {"v": ["2"], "screen": ["learn"]}


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://reader.example/", "https://reader.example/?screen=learn"),
        ("https://reader.example/app", "https://reader.example/app?screen=learn"),
        ("https://reader.example/?v=2", "https://reader.example/?v=2&screen=learn"),
        ("https://reader.example/?screen=books", "https://reader.example/?screen=learn"),
        ("https://reader.example/#top", "https://reader.example/?screen=learn#top"),
    ],
)
def test_with_query_param_keeps_the_rest_of_the_url(url, expected):
    assert with_query_param(url, "screen", "learn") == expected


async def test_decks_entry_creates_no_deck(routed):
    # The bot's old list created «Общая» - now the reader's GET /api/decks does
    await routed["send"]("/decks")

    async with routed["session_factory"]() as session:
        assert (await session.scalars(select(Deck))).all() == []


# --- old buttons in the chat history ------------------------------------------------


# One per filter (bot/handlers.py: learn:, decks:, noteedit, delnote:,
# /add's picker adddeck: and addnewdeck:).
@pytest.mark.parametrize(
    "data, answer",
    [
        ("learn:rate:c1:3", LEARN_MOVED_TEXT),
        ("decks:open:d1:0", DECKS_MOVED_TEXT),
        ("noteeditfield:n1:lemma", DECKS_MOVED_TEXT),
        ("delnote:n1", DECKS_MOVED_TEXT),
        ("adddeck:abc123:d1", OLD_PICKER_TEXT),
        ("addnewdeck:abc123", OLD_PICKER_TEXT),
    ],
)
async def test_old_button_is_answered_without_a_message(routed, data, answer):
    sent = await routed["tap"](data)

    assert [type(m) for m in sent] == [AnswerCallbackQuery]
    assert sent[0].text == answer


async def test_old_delete_button_deletes_nothing(routed):
    async with routed["session_factory"]() as session:
        deck = await create_deck(session, 1, "Общая")
        session.add(
            Note(
                id="n1",
                user_id=1,
                lemma="hakea",
                translation_ru="искать",
                example_fi="Haen töitä.",
                example_ru="Я ищу работу.",
                kind=NoteKind.word,
                deck_id=deck.id,
                meta={},
            )
        )
        await session.commit()

    await routed["tap"]("delnote:n1")

    assert await _notes(routed["session_factory"]) == [("hakea", "Общая")]


# --- unknown commands ---------------------------------------------------------------


@pytest.mark.parametrize("text", ["/foo", "/foo bar", "/cancel", "/Learn", "/add", "/add hakea"])
async def test_unknown_command_gets_an_answer(routed, text):
    assert [m.text for m in await routed["send"](text)] == [UNKNOWN_COMMAND_TEXT]


@pytest.mark.parametrize("text", ["/help", "/decks"])
async def test_known_commands_are_not_unknown(routed, text):
    replies = [m.text for m in await routed["send"](text)]

    assert replies
    assert UNKNOWN_COMMAND_TEXT not in replies
