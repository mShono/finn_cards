"""Another user's text never reaches the log (plan
2026-11-20-kirjakaveri-reader, Р1): end to end, at DEBUG, with the
production handler and every logger on - the bot (a message, a text, a
word, a phrase, a .txt, an instruction, a photo with a caption, an error
quoting the text) and the reader (a lookup, a phrase, an error). Only the
owner (OWNER_USER_ID) gets the update's preview and an error's message.

User 1 sends everything; the owner is someone else (99) unless a test says
otherwise. The texts are the fixtures' own, so any of their words in the
log is a leak."""

import io
import logging

import pytest
from aiogram import Bot
from aiohttp.test_utils import TestClient, TestServer
from bot_helpers import RecordingSession, make_breaker, make_settings, routed_dispatcher
from bot_helpers import tg_text_update as text_update
from reader_helpers import build_app
from test_bot_photos import READER_URL as PHOTOS_URL
from test_bot_photos import TITLE as PHOTO_TITLE
from test_bot_photos import bot  # noqa: F401 - fixture
from test_bot_texts import (  # noqa: F401 - fixtures
    INSTRUCTION,
    LONG_EN,
    LONG_FI,
    LONG_FI_TITLE,
    READER_URL,
    _buttons,
    routed,
    session_factory,
)
from test_instructions import AT_HOME, answer
from test_reader_lookup import body, lookup_openai, make_book
from test_reader_phrase import OON_TALOSSA, address, phrase_openai

from kielikaveri.bot import texts as bot_texts
from kielikaveri.instructions import MOVE, TEXT_ACTION
from kielikaveri.logging_config import setup_logging
from kielikaveri.reader import app as reader_app

OWNER_ID = 99  # not the sender
SENDER = 1
# Quoted by the errors below: in the log only if an error's message is.
ERROR_SECRET = "Лиловый бегемот Евлампий"

# Every piece of the user's text and of the answers about it.
BOT_SECRETS = [
    "Huomenna",
    "lunta",
    "vettä",
    "talossa",
    "Asun",
    "Helsing",
    "translate it",
    "test message",
    LONG_FI_TITLE,
    "дом",
    "дома",
    "Kela",
    "Olen",
    ERROR_SECRET,
]
PHOTO_SECRETS = ["Kalle", "rannalla", "aaltoja", "pullon", "Секрет", PHOTO_TITLE]
READER_SECRETS = ["talossa", "Mä oon", "Pavlivka", "sanoi", "доме", "сказал", ERROR_SECRET]

# Third parties that log at DEBUG; production (setup_logging("DEBUG"))
# leaves them on, except aiosqlite (forced to INFO there). Not sqlalchemy:
# it pins its own logger to WARNING on import, as in production.
_THIRD_PARTY = ("aiogram", "openai", "httpx", "httpx2", "aiohttp", "asyncio")


@pytest.fixture
def full_log():
    """Every record, formatted by the production console handler at DEBUG,
    tracebacks included - into a string."""
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    saved_levels = {name: logging.getLogger(name).level for name in (*_THIRD_PARTY, "aiosqlite")}
    for name in _THIRD_PARTY:
        logging.getLogger(name).setLevel(logging.NOTSET)
    setup_logging("DEBUG")
    stream = io.StringIO()
    root.handlers[0].setStream(stream)
    yield stream
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)
    for name, level in saved_levels.items():
        logging.getLogger(name).setLevel(level)


def assert_clean(text: str, secrets: list[str]) -> None:
    for secret in secrets:
        assert secret not in text, secret


async def explode(*args, **kwargs):
    raise ValueError(f"не разобрала «{ERROR_SECRET}»: {LONG_FI}")


async def process(update, settings, session_factory):  # noqa: F811
    """As polling runs an update: dp._process_update, which logs an
    error itself ("Cause exception ..." with its message)."""
    tg_bot = Bot(token="42:TEST", session=RecordingSession())
    return await routed_dispatcher()._process_update(
        tg_bot,
        update,
        session_factory=session_factory,
        settings=settings,
        breaker=make_breaker(),
        translator=None,
    )


async def test_the_bot_never_logs_another_users_text(
    routed,  # noqa: F811
    session_factory,  # noqa: F811
    full_log,
    monkeypatch,
):
    settings = make_settings(reader_url=READER_URL, owner_user_id=OWNER_ID)
    routed.settings["value"] = settings

    await routed.send(LONG_FI)
    [breakdown] = await routed.send("talossa")
    await routed.tap(_buttons(breakdown)[0].callback_data)
    [phrase] = await routed.send("Asun Helsingissä")
    for button in _buttons(phrase):
        await routed.tap(button.callback_data)
    [question] = await routed.send(LONG_EN)
    await routed.tap(_buttons(question)[0].callback_data)
    await routed.upload(LONG_FI.replace("lunta", "vettä"))
    monkeypatch.setitem(INSTRUCTION, "answer", AT_HOME)
    [reply] = await routed.send("как сказать «я дома»")
    for button in _buttons(reply):
        await routed.tap(button.callback_data)
    monkeypatch.setitem(INSTRUCTION, "answer", answer(kind=TEXT_ACTION, action=MOVE, folder="Kela"))
    [question] = await routed.send("положи в папку Kela")
    await routed.tap(_buttons(question)[0].callback_data)
    # An error whose message quotes the text, the way polling meets it.
    monkeypatch.setattr(bot_texts, "save_text", explode)
    await process(text_update(900, LONG_FI), settings, session_factory)

    text = full_log.getvalue()
    assert "event=texts.create" in text
    assert "event=instructions.text_action" in text
    assert "event=update_received.detail" not in text
    assert "event=request_completed.error error=ValueError" in text
    assert "Traceback (most recent call last)" in text  # the stack is still there
    assert_clean(text, BOT_SECRETS)


async def test_a_photo_and_its_caption_never_reach_the_log(bot, full_log):  # noqa: F811
    bot.state.settings = make_settings(reader_url=PHOTOS_URL, owner_user_id=OWNER_ID)

    await bot.feed(bot.photo("p3", caption="положи в папку Секрет"))
    await bot.feed(bot.photo("p1", album="g1"), bot.photo("p2", album="g1", caption="Секрет"))

    text = full_log.getvalue()
    assert "event=ocr.done" in text
    assert "event=update_received.detail" not in text
    assert_clean(text, PHOTO_SECRETS)


async def test_the_reader_never_logs_another_users_text(
    session_factory,  # noqa: F811
    tmp_path,
    full_log,
    monkeypatch,
):
    _, chapter_id, _ = await make_book(session_factory)
    # One fake for both: the word's call and the phrase's.
    fake = lookup_openai()
    fake.answers.update(phrase_openai().answers)
    app = build_app(session_factory, tmp_path, client=fake, owner_user_id=OWNER_ID)
    async with TestClient(TestServer(app)) as client:
        r = await client.post("/api/lookup", json=body(chapter_id), headers=header())
        assert r.status == 200
        r = await client.post(
            "/api/phrase", json=address(chapter_id, OON_TALOSSA), headers=header()
        )
        assert r.status == 200
        # Something unexpected, its message quoting the text: aiohttp logs it.
        monkeypatch.setattr(reader_app, "lookup", explode)
        r = await client.post("/api/lookup", json=body(chapter_id, token=0), headers=header())
        assert r.status == 500

    text = full_log.getvalue()
    assert "event=reader.lookup " in text
    assert "event=reader.phrase " in text
    assert "LoggedError: ValueError" in text
    assert_clean(text, READER_SECRETS)


# --- the owner, as before ----------------------------------------------------------------


async def test_the_owner_still_gets_the_preview_and_the_errors_message(
    routed,  # noqa: F811
    session_factory,  # noqa: F811
    full_log,
    monkeypatch,
):
    settings = make_settings(reader_url=READER_URL, owner_user_id=SENDER)
    routed.settings["value"] = settings

    await routed.send(LONG_FI)
    monkeypatch.setattr(bot_texts, "save_text", explode)
    await process(text_update(900, LONG_FI), settings, session_factory)

    text = full_log.getvalue()
    assert "event=update_received.detail text='Huomenna sataa lunta" in text
    assert ERROR_SECRET in text  # the error's own message, for debugging


def header():
    from test_reader import header as signed

    return signed()


@pytest.mark.parametrize(("value", "owner"), [("", 0), (" ", 0), ("99", 99)])
def test_owner_user_id_left_empty_as_in_env_example_means_nobody(monkeypatch, value, owner):
    from kielikaveri.config import Settings

    monkeypatch.setenv("OWNER_USER_ID", value)
    assert Settings(_env_file=None).owner_user_id == owner
