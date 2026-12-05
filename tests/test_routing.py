"""Commands and menu buttons sent while a handler waits for free-text input,
routed through bot/main.py's real Dispatcher (see InputEscapeMiddleware)."""

import re
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.fsm.storage.base import StorageKey
from aiogram.methods import SendMessage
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

from kielikaveri.bot.add import (
    UNKNOWN_COMMAND_TEXT,
    WORDS_NOT_SAVED_TEXT,
    AddStates,
)
from kielikaveri.bot.handlers import DECKS_ENTRY_TEXT, DELETE_ENTRY_TEXT, SEND_TEXT_HINT
from kielikaveri.db.engine import create_all, make_engine, make_session_factory
from kielikaveri.db.models import Deck, Note
from kielikaveri.ingest import TokenUsage

READER_URL = "https://reader.example/"


@pytest.fixture
async def routed(tmp_path, monkeypatch):
    engine = make_engine(f"sqlite+aiosqlite:///{tmp_path}/test.db")
    await create_all(engine)
    session_factory = make_session_factory(engine)
    # Normally WhitelistMiddleware's job, on the first update - the helpers
    # below insert rows before any update is sent.
    await add_users(session_factory, 1)

    # Any text that reaches the chat must be visible, never a real LLM call
    check = AsyncMock(return_value=("Ответ", False, [], TokenUsage(1, 1, 2)))
    monkeypatch.setattr("kielikaveri.bot.add.check_and_suggest", check)

    dp = routed_dispatcher()
    telegram = RecordingSession()
    bot = Bot(token="42:TEST", session=telegram)
    key = StorageKey(bot_id=bot.id, chat_id=1, user_id=1)
    # The Dispatcher (and its storage) is shared across tests
    await dp.storage.set_state(key, None)
    await dp.storage.set_data(key, {})
    context = {
        "session_factory": session_factory,
        "settings": make_settings(reader_url=READER_URL),
        "breaker": make_breaker(),
    }

    async def send(text: str) -> list[str]:
        since = len(telegram.sent)
        await dp.feed_update(bot, tg_text_update(len(telegram.sent) + 1, text), **context)
        return [m.text for m in telegram.sent[since:] if isinstance(m, SendMessage)]

    async def tap(data: str) -> list[str]:
        since = len(telegram.sent)
        await dp.feed_update(bot, tg_callback_update(len(telegram.sent) + 1, data), **context)
        return [m.text for m in telegram.sent[since:] if isinstance(m, SendMessage)]

    async def get_state() -> str | None:
        return await dp.storage.get_state(key)

    async def get_data() -> dict:
        return await dp.storage.get_data(key)

    async def set_state(state, data: dict | None = None) -> None:
        await dp.storage.set_state(key, state)
        await dp.storage.set_data(key, data or {})

    yield {
        "session_factory": session_factory,
        "check": check,
        "send": send,
        "tap": tap,
        "get_state": get_state,
        "get_data": get_data,
        "set_state": set_state,
        "sent": telegram.sent,
    }
    await dp.storage.set_state(key, None)
    await dp.storage.set_data(key, {})
    await engine.dispose()


async def _deck_names(session_factory) -> list[str]:
    async with session_factory() as session:
        return list((await session.scalars(select(Deck.name))).all())


# --- AddStates.naming_new_deck ------------------------------------------------------

NAMING_DATA = {"batch_id": "abc123", "candidates": [WORD_CANDIDATE]}


@pytest.mark.parametrize(
    "text, expected_reply",
    [
        ("/delete hakea", DELETE_ENTRY_TEXT),
        ("🗂 Колоды", DECKS_ENTRY_TEXT),
        ("/help", "Что можно прислать"),
    ],
)
async def test_command_during_deck_naming_runs_the_command_and_creates_no_deck(
    routed, text, expected_reply
):
    await routed["set_state"](AddStates.naming_new_deck, NAMING_DATA)

    replies = await routed["send"](text)

    # After the warning about the unsaved words
    assert replies[0] == WORDS_NOT_SAVED_TEXT
    assert replies[1].startswith(expected_reply)
    assert await routed["get_state"]() is None
    assert await _deck_names(routed["session_factory"]) == []


@pytest.mark.parametrize("text", ["💬 Добавить", "/add"])
async def test_add_prompt_during_deck_naming_drops_the_naming(routed, text):
    await routed["set_state"](AddStates.naming_new_deck, NAMING_DATA)

    replies = await routed["send"](text)
    # After the warning about the unsaved words
    # /add's prompt, or the old button's hint (П11)
    assert replies[-1].startswith("Просто")
    assert await routed["get_state"]() is None

    # The next text goes to the chat, not into a deck name (Russian: the
    # old chat; Finnish goes to bot/texts.py since П11)
    await routed["send"]("Как сказать «я учу финский»?")
    routed["check"].assert_awaited_once()
    assert await _deck_names(routed["session_factory"]) == []


@pytest.mark.parametrize("text", ["/cancel", "отмена", "Отмена"])
async def test_cancel_during_deck_naming_creates_no_deck(routed, text):
    await routed["set_state"](AddStates.naming_new_deck, NAMING_DATA)

    assert await routed["send"](text) == [
        "Отменено, слова не сохранила. Чтобы сохранить, пришли текст ещё раз."
    ]
    assert await _deck_names(routed["session_factory"]) == []
    assert await routed["get_state"]() is None
    async with routed["session_factory"]() as session:
        assert (await session.scalars(select(Note))).all() == []


async def test_plain_name_during_deck_naming_still_creates_the_deck(routed):
    await routed["set_state"](AddStates.naming_new_deck, NAMING_DATA)

    await routed["send"]("Из книги")

    assert await _deck_names(routed["session_factory"]) == ["Из книги"]


async def test_new_deck_prompt_names_a_word_that_cancels_it(routed):
    await routed["set_state"](AddStates.choosing_deck, NAMING_DATA)
    cancelled_reply = "Отменено, слова не сохранила. Чтобы сохранить, пришли текст ещё раз."

    (prompt,) = await routed["tap"]("addnewdeck:abc123")
    # The cancel was invisible: the prompt only asked for a name
    (offered,) = re.findall(r"«(.+?)»", prompt)

    assert await routed["send"](offered) == [cancelled_reply]
    assert await _deck_names(routed["session_factory"]) == []
    assert await routed["get_state"]() is None


# --- AddStates.awaiting_instruction (clarifying question) ---------------------------

QUESTION_DATA = {"pending_text": "kuusi"}


@pytest.mark.parametrize("text", ["💬 Добавить", "🗂 Колоды", "/help"])
async def test_navigation_during_question_drops_the_question(routed, text):
    await routed["set_state"](AddStates.awaiting_instruction, QUESTION_DATA)

    await routed["send"](text)
    assert await routed["get_state"]() is None

    # The next text is a fresh one, not an answer about "kuusi"
    await routed["send"]("Где живёт Калле?")
    routed["check"].assert_awaited_once()
    assert routed["check"].await_args.kwargs["context_text"] is None


async def test_plain_answer_to_question_still_carries_the_context(routed):
    await routed["set_state"](AddStates.awaiting_instruction, QUESTION_DATA)

    await routed["send"]("ель")

    routed["check"].assert_awaited_once()
    assert routed["check"].await_args.kwargs["context_text"] == "kuusi"


# --- states outside InputEscapeMiddleware -------------------------------------------


async def test_old_edit_menu_cancel_leaves_a_deck_pick_alone(routed):
    await routed["set_state"](AddStates.choosing_deck, NAMING_DATA)

    await routed["tap"]("noteeditcancel")

    assert await routed["get_state"]() == AddStates.choosing_deck.state
    assert await routed["get_data"]() == NAMING_DATA


async def test_old_add_button_only_hints(routed):
    replies = await routed["send"]("💬 Добавить")

    assert replies == [SEND_TEXT_HINT]


@pytest.mark.parametrize(
    "state, data",
    [
        (AddStates.naming_new_deck, NAMING_DATA),
        # A state no router knows (a flow since removed)
        ("OldStates:waiting", {"note_id": "n1"}),
    ],
)
async def test_start_resets_any_state(routed, state, data):
    await routed["set_state"](state, data)

    replies = await routed["send"]("/start")

    # Deck naming warns about its unsaved words first
    assert replies[-1].startswith("Привет!")
    assert await routed["get_state"]() is None


# --- unknown commands ---------------------------------------------------------------


@pytest.mark.parametrize("text", ["/foo", "/foo bar", "/cancel", "/Learn"])
async def test_unknown_command_gets_an_answer(routed, text):
    assert await routed["send"](text) == [UNKNOWN_COMMAND_TEXT]
    routed["check"].assert_not_awaited()


async def test_unknown_command_during_input_drops_the_input(routed):
    await routed["set_state"](AddStates.naming_new_deck)

    assert await routed["send"]("/foo") == [UNKNOWN_COMMAND_TEXT]
    assert await routed["get_state"]() is None
    assert await _deck_names(routed["session_factory"]) == []


@pytest.mark.parametrize("text", ["/help", "/decks"])
async def test_known_commands_are_not_unknown(routed, text):
    replies = await routed["send"](text)

    assert replies
    assert UNKNOWN_COMMAND_TEXT not in replies


# --- words not saved yet (UnsavedWordsMiddleware) -----------------------------------


@pytest.mark.parametrize("text", ["📚 Учить", "🗂 Колоды", "💬 Добавить", "/help", "/foo"])
async def test_leaving_deck_naming_warns_the_words_are_lost(routed, text):
    await routed["set_state"](AddStates.naming_new_deck, NAMING_DATA)

    replies = await routed["send"](text)

    # Warning first, then the command itself still runs
    assert replies[0] == WORDS_NOT_SAVED_TEXT
    assert len(replies) > 1
    assert await routed["get_state"]() != AddStates.naming_new_deck.state


async def test_naming_the_deck_gives_no_warning(routed, monkeypatch):
    save = AsyncMock()
    monkeypatch.setattr("kielikaveri.bot.add._save_candidates_and_report", save)
    await routed["set_state"](AddStates.naming_new_deck, NAMING_DATA)

    replies = await routed["send"]("Из книги")

    assert WORDS_NOT_SAVED_TEXT not in replies
    save.assert_awaited_once()


@pytest.mark.parametrize("text", ["📚 Учить", "/learn", "/start"])
async def test_learn_or_start_during_deck_pick_warns_the_words_are_lost(routed, text):
    await routed["set_state"](AddStates.choosing_deck, NAMING_DATA)

    replies = await routed["send"](text)

    assert replies[0] == WORDS_NOT_SAVED_TEXT
    assert len(replies) > 1
    assert await routed["get_state"]() != AddStates.choosing_deck.state


@pytest.mark.parametrize("text", ["🗂 Колоды", "/decks", "/help", "💬 Добавить", "/add"])
async def test_browsing_during_deck_pick_keeps_the_words_quietly(routed, text):
    await routed["set_state"](AddStates.choosing_deck, NAMING_DATA)

    replies = await routed["send"](text)

    assert WORDS_NOT_SAVED_TEXT not in replies
    # The picker's buttons still work afterwards
    assert await routed["get_state"]() == AddStates.choosing_deck.state
    assert await routed["get_data"]() == NAMING_DATA


async def test_learn_without_pending_words_gives_no_warning(routed):
    replies = await routed["send"]("📚 Учить")

    assert WORDS_NOT_SAVED_TEXT not in replies
