"""Two users on one bot and one database (plan 2026-11-20-kirjakaveri-reader,
Р1), end to end: the bot, the reader API and learning.

- A brand new user (no `users` row, nothing at all) goes /start → a
  Finnish text → its button → tap → ➕ → a learning session: «📥 Входящие»
  and the deck the word goes to are made on the way.
- A, the owner, does the same with the same text. B then sees nothing of
  A's: not in folders, texts, decks, search or learning, and not by a
  direct id - every read is 404 and every change of A's rows is refused
  and leaves them as they were.
- A's reader limit spent, B still looks words up.

Slow: run with `uv run pytest -m "" tests/test_two_users.py` (CI always does).
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest
from aiogram import Bot
from aiogram.methods import SendMessage
from aiogram.types import Chat, Update
from aiogram.types import Message as TgMessage
from aiogram.types import User as TgUser
from aiohttp.test_utils import TestClient, TestServer
from bot_helpers import RecordingSession, make_settings, routed_dispatcher
from conftest import add_users
from reader_helpers import build_app
from sqlalchemy import func, select
from test_e2e import FI_SENTENCE_RU, FI_TEXT, TAKKI, text_openai
from test_reader import header

from kielikaveri.bot import texts as bot_texts
from kielikaveri.bot.handlers import START_TEXT
from kielikaveri.bot.middleware import WhitelistMiddleware
from kielikaveri.db.engine import make_engine, make_session_factory
from kielikaveri.db.models import Card, Deck, Folder, Note, User
from kielikaveri.llm.breaker import CircuitOpenError, UserBreakers
from kielikaveri.reader.app import READER_BREAKERS
from kielikaveri.reader.fi_lookup import FI_LOOKUP_SCHEMA_NAME
from kielikaveri.translate.fst_check import words

pytestmark = pytest.mark.slow
FI_WORDS = words(FI_TEXT.split("\n")[0])


def _schema(p: dict) -> dict:
    return p["_request"]["text"]["format"]["schema"]["properties"]


READER_URL = "https://reader.example/app?v=3"
A, B = 1, 3  # B: not one of conftest's users - a clean newcomer


@pytest.fixture
async def session_factory(db_url):
    """Only A exists; B comes in through the bot, as a newcomer does."""
    engine = make_engine(db_url)
    factory = make_session_factory(engine)
    await add_users(factory, A)
    yield factory
    await engine.dispose()


@pytest.fixture
def bot_for_both(monkeypatch):
    """The real dispatcher with A and B whitelisted (it is built for user 1
    once per process: its WhitelistMiddleware's set is swapped here)."""
    dp = routed_dispatcher()
    [whitelist] = [
        m for m in dp.update.outer_middleware._middlewares if isinstance(m, WhitelistMiddleware)
    ]
    monkeypatch.setattr(whitelist, "_whitelist", {A, B})
    monkeypatch.setattr(whitelist, "_known_users", type(whitelist._known_users)())
    return dp


async def send(dp, session_factory, user_id: int, text: str, fake, monkeypatch) -> SendMessage:
    monkeypatch.setattr(bot_texts, "make_client", lambda *a, **k: fake)
    telegram = RecordingSession()
    bot = Bot(token="42:TEST", session=telegram)
    update = Update(
        update_id=user_id * 100 + len(text),
        message=TgMessage(
            message_id=1,
            date=datetime.now(UTC),
            chat=Chat(id=user_id, type="private"),
            from_user=TgUser(id=user_id, is_bot=False, first_name=f"U{user_id}"),
            text=text,
        ),
    )
    await dp.feed_update(
        bot,
        update,
        session_factory=session_factory,
        settings=make_settings(reader_url=READER_URL, owner_user_id=A),
        breakers=UserBreakers(60, timedelta(minutes=10)),
        translator=MagicMock(),
    )
    [reply] = [m for m in telegram.sent if isinstance(m, SendMessage)]
    return reply


async def call(client, user_id: int, method: str, path: str, body=None):
    return await client.request(method, path, json=body, headers=header(user_id=user_id))


async def ok(client, user_id: int, method: str, path: str, body=None) -> dict:
    response = await call(client, user_id, method, path, body)
    assert response.status == 200, (user_id, path, response.status, await response.text())
    return await response.json()


async def text_to_card(dp, session_factory, client, user_id, fake, monkeypatch) -> dict:
    """The newcomer's path: a text in the bot → the reader → tap → ➕ →
    learning. Returns the ids it made."""
    reply = await send(dp, session_factory, user_id, FI_TEXT, fake, monkeypatch)
    [[button]] = reply.reply_markup.inline_keyboard
    [text_id] = parse_qs(urlsplit(button.web_app.url).query)["id"]
    opened = (await ok(client, user_id, "GET", f"/api/texts/{text_id}"))["text"]
    chapter_id = opened["chapters"][0]["id"]
    word = {"chapter_id": chapter_id, "paragraph": 0, "token": TAKKI}
    assert (await ok(client, user_id, "POST", "/api/lookup", word))["lemma"] == "takki"
    assert (await ok(client, user_id, "POST", "/api/cards", word))["status"] == "saved"
    started = await ok(client, user_id, "POST", "/api/learn/start", {"deck_id": None, "side": "fi"})
    assert started["state"] == "card"
    assert started["card"]["lemma"] == "takki"
    folders = (await ok(client, user_id, "GET", "/api/folders"))["folders"]
    decks = (await ok(client, user_id, "GET", "/api/decks"))["decks"]
    [deck] = [d for d in decks if d["notes"]]
    [note] = (await ok(client, user_id, "GET", f"/api/decks/{deck['id']}/notes"))["notes"]
    return {
        "text": text_id,
        "chapter": chapter_id,
        "word": word,
        "session": started["session"],
        "card": started["card"]["id"],
        "folders": [f["id"] for f in folders],
        "deck": deck["id"],
        "decks": [d["id"] for d in decks],
        "note": note["id"],
    }


async def snapshot(session_factory, user_id: int) -> tuple:
    """Everything of one user's, to compare before and after B's attempts."""
    async with session_factory() as session:
        rows = []
        for model in (Folder, Deck, Note, Card):
            found = await session.scalars(
                select(model).where(model.user_id == user_id).order_by(model.id)
            )
            rows.append(
                [{c.name: getattr(r, c.name) for c in model.__table__.columns} for r in found.all()]
            )
        return tuple(map(repr, rows))


async def test_a_newcomer_goes_from_start_to_learning_and_never_sees_the_others(
    session_factory, bot_for_both, tmp_path, monkeypatch
):
    dp = bot_for_both
    fake = text_openai()
    app = build_app(session_factory, tmp_path, client=fake, whitelist=f"{A},{B}", owner_user_id=A)
    async with TestClient(TestServer(app)) as client:
        # The newcomer: /start, then the whole path with nothing made beforehand.
        assert (await send(dp, session_factory, B, "/start", fake, monkeypatch)).text == (
            START_TEXT
        )
        async with session_factory() as session:
            assert await session.get(User, B) is not None
            assert await session.scalar(select(func.count()).where(Deck.user_id == B)) == 0
        theirs = await text_to_card(dp, session_factory, client, B, fake, monkeypatch)
        async with session_factory() as session:
            names = set(await session.scalars(select(Folder.name).where(Folder.user_id == B)))
        assert "📥 Входящие" in names

        # The owner, the same text and word: rows of their own.
        mine = await text_to_card(dp, session_factory, client, A, fake, monkeypatch)
        assert not set(mine["folders"]) & set(theirs["folders"])
        assert not set(mine["decks"]) & set(theirs["decks"])
        assert mine["note"] != theirs["note"] and mine["card"] != theirs["card"]
        before = await snapshot(session_factory, A)

        # B lists only their own.
        assert {f["id"] for f in (await ok(client, B, "GET", "/api/folders"))["folders"]} == set(
            theirs["folders"]
        )
        assert {d["id"] for d in (await ok(client, B, "GET", "/api/decks"))["decks"]} == set(
            theirs["decks"]
        )
        found = (await ok(client, B, "GET", "/api/notes/search?q=takki"))["notes"]
        assert [n["id"] for n in found] == [theirs["note"]]
        books = (await ok(client, B, "GET", "/api/books"))["books"]
        assert [b["id"] for b in books] == [theirs["text"]]  # texts are listed there too

        # Learning: B's session holds B's card only; A's session and card are not B's.
        again = await ok(client, B, "POST", "/api/learn/start", {"deck_id": None, "side": "fi"})
        assert again["card"]["id"] == theirs["card"]
        for path, body in (
            ("/api/learn/start", {"deck_id": mine["deck"], "side": "fi"}),
            (
                "/api/learn/review",
                {"session": mine["session"], "card_id": mine["card"], "rating": 3},
            ),
            (
                "/api/learn/review",
                {"session": again["session"], "card_id": mine["card"], "rating": 3},
            ),
            ("/api/learn/undo", {"session": mine["session"]}),
            ("/api/learn/tts", {"session": mine["session"], "card_id": mine["card"]}),
        ):
            response = await call(client, B, "POST", path, body)
            assert response.status in (404, 409), (path, response.status)

        # A's rows by their ids: nothing to read, nothing to change.
        reads = [
            ("GET", f"/api/texts/{mine['text']}", None),
            ("GET", f"/api/texts/{mine['text']}/paragraphs", None),
            ("GET", f"/api/chapters/{mine['chapter']}", None),
            ("GET", f"/api/folders/{mine['folders'][0]}/texts", None),
            ("GET", f"/api/decks/{mine['deck']}/notes", None),
            ("GET", f"/api/notes/{mine['note']}", None),
            ("POST", "/api/lookup", mine["word"]),
            ("POST", "/api/cards", mine["word"]),
            ("POST", "/api/lemma", mine["word"]),
            ("POST", f"/api/notes/{mine['note']}/tts", {"what": "lemma"}),
        ]
        changes = [
            ("PATCH", f"/api/texts/{mine['text']}", {"title": "B was here"}),
            ("PUT", f"/api/texts/{mine['text']}/paragraphs", {"paragraphs": ["B"]}),
            ("DELETE", f"/api/texts/{mine['text']}", None),
            ("PATCH", f"/api/folders/{mine['folders'][0]}", {"name": "B"}),
            ("DELETE", f"/api/folders/{mine['folders'][0]}", None),
            ("PATCH", f"/api/decks/{mine['deck']}", {"name": "B"}),
            ("DELETE", f"/api/decks/{mine['deck']}", None),
            ("PATCH", f"/api/notes/{mine['note']}", {"translation_ru": "B"}),
            ("DELETE", f"/api/notes/{mine['note']}", None),
            ("POST", f"/api/notes/{mine['note']}/move", {"deck_id": theirs["deck"]}),
            # B's own note into A's deck: the target must be B's too.
            ("POST", f"/api/notes/{theirs['note']}/move", {"deck_id": mine["deck"]}),
            # B's text into A's folder.
            ("PATCH", f"/api/texts/{theirs['text']}", {"folder_id": mine["folders"][0]}),
        ]
        for method, path, body in reads + changes:
            response = await call(client, B, method, path, body)
            assert response.status == 404, (method, path, response.status)

        # A's reader limit spent: A's next word is refused, B's is looked up.
        spent = app[READER_BREAKERS].for_user(A)
        with pytest.raises(CircuitOpenError):
            while True:
                spent.check(datetime.now(UTC))
        fake.answers[FI_LOOKUP_SCHEMA_NAME] = lambda p: {
            "lemma": "lumi",
            "pos": "substantiivi",
            "form_ru": "партитив ед. ч.",
            "translation_ru": "снег",
            "puhekieli": None,
            **({"sentence_ru": FI_SENTENCE_RU} if "sentence_ru" in _schema(p) else {}),
        }
        lunta = {"token": FI_WORDS.index("lunta")}
        refused = await call(client, A, "POST", "/api/lookup", {**mine["word"], **lunta})
        assert refused.status == 503
        looked_up = await ok(client, B, "POST", "/api/lookup", {**theirs["word"], **lunta})
        assert looked_up["lemma"] == "lumi"

    assert await snapshot(session_factory, A) == before
