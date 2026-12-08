"""End-to-end scenarios across the bot, the reader API and learning, on one
database (Д1.2): each piece has its own tests, these check that they fit.

- A Finnish text sent to the bot → its button → the text in the reader →
  tap → ➕ → a learning session → review → undo.
- A book's chapter → tap on a phrase → ➕ → the note screen → a learning
  session with the pattern card.

Both also check that no text of the user's reaches the log at DEBUG.
Slow: run with `uv run pytest -m "" tests/test_e2e.py` (CI always does).
"""

import logging
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest
from aiogram import Bot
from aiogram.fsm.storage.base import StorageKey
from aiogram.methods import SendMessage
from aiohttp.test_utils import TestClient, TestServer
from bot_helpers import (
    RecordingSession,
    make_breaker,
    make_settings,
    routed_dispatcher,
    tg_text_update,
)
from reader_helpers import FakeOpenAI, build_app
from sqlalchemy import func, select, text
from test_reader import header
from test_reader_cards import cards_openai
from test_reader_lookup import make_book
from test_reader_phrase import OON_TALOSSA, TEXT_PIECES, phrase_openai

from kielikaveri.bot import texts as bot_texts
from kielikaveri.db.models import Review
from kielikaveri.reader.excerpt import EXCERPT_SCHEMA_NAME
from kielikaveri.reader.fi_lookup import FI_LOOKUP_SCHEMA_NAME
from kielikaveri.texts_core import TITLE_SCHEMA_NAME
from kielikaveri.translate.fst_check import words

pytestmark = pytest.mark.slow

READER_URL = "https://reader.example/app?v=3"
FI_TEXT = (
    "Huomenna sataa lunta koko päivän, joten ota lämmin takki mukaan.\n"
    "Bussit kulkevat myöhässä, ja kannattaa lähteä aikaisin."
)
FI_SENTENCE_RU = "Завтра весь день будет идти снег, так что возьми тёплую куртку."
TAKKI = words(FI_TEXT.split("\n")[0]).index("takki")


def _fi_lookup(p: dict) -> dict:
    answer = {
        "lemma": "takki",
        "pos": "substantiivi",
        "form_ru": "номинатив ед. ч.",
        "translation_ru": "куртка",
        "puhekieli": None,
    }
    assert p["word"] == "takki"
    if "sentence_ru" in p["_request"]["text"]["format"]["schema"]["properties"]:
        answer["sentence_ru"] = FI_SENTENCE_RU
    return answer


def text_openai() -> FakeOpenAI:
    """Everything a Finnish text needs: its title, the fi lookup, the excerpt."""
    return FakeOpenAI(
        {
            TITLE_SCHEMA_NAME: lambda p: {"title": "Про снег"},
            FI_LOOKUP_SCHEMA_NAME: _fi_lookup,
            EXCERPT_SCHEMA_NAME: lambda p: {
                "fragment_fi": p["sentence_fi"],
                "fragment_ru": p["original_ru"],
            },
        }
    )


async def send_to_bot(session_factory, fake, monkeypatch, message: str) -> SendMessage:
    """`message` from user 1 through the whole dispatcher; the bot's one reply."""
    monkeypatch.setattr(bot_texts, "make_client", lambda *a, **k: fake)
    dp = routed_dispatcher()
    telegram = RecordingSession()
    bot = Bot(token="42:TEST", session=telegram)
    key = StorageKey(bot_id=bot.id, chat_id=1, user_id=1)
    await dp.storage.set_state(key, None)
    await dp.storage.set_data(key, {})
    await dp.feed_update(
        bot,
        tg_text_update(1, message),
        session_factory=session_factory,
        settings=make_settings(reader_url=READER_URL),
        breaker=make_breaker(),
        translator=MagicMock(),
    )
    [reply] = [m for m in telegram.sent if isinstance(m, SendMessage)]
    return reply


async def api(client, method: str, path: str, body=None) -> dict:
    response = await client.request(method, path, json=body, headers=header())
    assert response.status == 200, (path, response.status, await response.text())
    return await response.json()


async def srs_columns(session_factory, card_id: str) -> tuple:
    async with session_factory() as session:
        row = await session.execute(
            text(
                "SELECT state, due, stability, difficulty, reps, lapses, step "
                "FROM cards WHERE id = :id"
            ),
            {"id": card_id},
        )
        return tuple(row.one())


def log_at_debug(caplog) -> None:
    """DEBUG, as on the server; aiosqlite is kept at INFO there too (it logs
    every statement with its parameters, logging_config._TEXT_LEAKING_LOGGERS)."""
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.INFO, logger="aiosqlite")


def assert_no_text_in_logs(caplog, pieces: list[str]) -> None:
    logged = "\n".join(r.getMessage() + (r.exc_text or "") for r in caplog.records)
    for piece in pieces:
        assert piece not in logged, piece


async def test_a_finnish_text_from_the_bot_to_a_review_and_its_undo(
    session_factory, tmp_path, monkeypatch, caplog
):
    log_at_debug(caplog)
    fake = text_openai()

    reply = await send_to_bot(session_factory, fake, monkeypatch, FI_TEXT)
    [[button]] = reply.reply_markup.inline_keyboard
    [text_id] = parse_qs(urlsplit(button.web_app.url).query)["id"]

    app = build_app(session_factory, tmp_path, client=fake)
    async with TestClient(TestServer(app)) as client:
        opened = (await api(client, "GET", f"/api/texts/{text_id}"))["text"]
        chapter_id = opened["chapters"][0]["id"]
        word = {"chapter_id": chapter_id, "paragraph": 0, "token": TAKKI}

        looked_up = await api(client, "POST", "/api/lookup", word)
        assert (looked_up["lemma"], looked_up["in_deck"]) == ("takki", False)
        saved = await api(client, "POST", "/api/cards", word)
        assert saved["status"] == "saved"
        assert (await api(client, "POST", "/api/lookup", word))["in_deck"] is True

        # The fresh card is in the very next session.
        started = await api(client, "POST", "/api/learn/start", {"deck_id": None, "side": "fi"})
        assert started["state"] == "card"
        card = started["card"]
        assert card["lemma"] == "takki"
        before = await srs_columns(session_factory, card["id"])

        rated = {"session": started["session"], "card_id": card["id"], "rating": 3}
        await api(client, "POST", "/api/learn/review", rated)
        assert await srs_columns(session_factory, card["id"]) != before
        undone = await api(client, "POST", "/api/learn/undo", {"session": started["session"]})

    assert undone["card"]["id"] == card["id"]
    assert await srs_columns(session_factory, card["id"]) == before
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(Review)) == 0
    assert_no_text_in_logs(caplog, ["sataa lunta koko", "Bussit kulkevat", FI_SENTENCE_RU])


async def test_a_phrase_of_a_book_chapter_becomes_a_pattern_card(session_factory, tmp_path, caplog):
    log_at_debug(caplog)
    _, chapter_id, _ = await make_book(session_factory)
    # One client for the whole chapter: the word lookup and the phrase.
    fake = FakeOpenAI({**cards_openai().answers, **phrase_openai().answers})
    phrase = {"chapter_id": chapter_id, **OON_TALOSSA}

    app = build_app(session_factory, tmp_path, client=fake)
    async with TestClient(TestServer(app)) as client:
        chapter = await api(client, "GET", f"/api/chapters/{chapter_id}")
        assert chapter["paragraphs"]
        explained = await api(client, "POST", "/api/phrase", phrase)
        saved = await api(client, "POST", "/api/phrase/cards", phrase)
        assert saved["status"] == "saved"

        decks = (await api(client, "GET", "/api/decks"))["decks"]
        [deck] = [d for d in decks if d["notes"]]
        [note] = (await api(client, "GET", f"/api/decks/{deck['id']}/notes"))["notes"]
        detail = await api(client, "GET", f"/api/notes/{note['id']}")
        assert detail["kind"] == "pattern"
        assert detail["translation_ru"] == explained["translation_ru"]

        started = await api(
            client, "POST", "/api/learn/start", {"deck_id": deck["id"], "side": "ru"}
        )
        card = started["card"]
        assert (card["kind"], card["lemma"]) == ("pattern", note["lemma"])
        start, end = card["phrase_span"]
        assert card["example_fi"][start:end] == "oon talossa"
        rated = {"session": started["session"], "card_id": card["id"], "rating": 3}
        await api(client, "POST", "/api/learn/review", rated)

    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(Review)) == 1
    assert_no_text_in_logs(caplog, TEXT_PIECES)
