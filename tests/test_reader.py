"""The reader Mini App's server side (plan 2026-11-20-kirjakaveri-reader,
"П2"): initData checks (reader/auth.py) and the /api the static app calls
(reader/app.py), through a real aiohttp test server."""

import hashlib
import hmac
import json
import logging
import re
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import urlencode

import openai
import pytest
from aiohttp.test_utils import TestClient, TestServer
from bot_helpers import make_settings
from reader_helpers import FakeOpenAI, build_app, stand_in_tts
from sqlalchemy import update

from kielikaveri.db.books import chapter_by_number, store_book
from kielikaveri.db.models import BookChapter, Card, CardType, ChapterStatus, Deck, Note, NoteKind
from kielikaveri.llm.breaker import BudgetExceededError, CircuitOpenError
from kielikaveri.reader.app import READER_BREAKERS, WARMUP, make_app
from kielikaveri.reader.auth import AuthError, user_id_from_header
from kielikaveri.translate.chapters import split_book
from kielikaveri.translate.fst_check import split_words, words

TOKEN = "123456:TEST"
OWNER = 1
STRANGER = 2
PARAGRAPH = "Он ушёл из дома рано утром, и никто не видел, куда он пошёл. " * 6
CHAPTERS = [["1", PARAGRAPH], ["2", PARAGRAPH], ["3", PARAGRAPH]]
BOOK_TEXT = "\n\n".join(["Название"] + [line for chapter in CHAPTERS for line in chapter])
FI = ["Hän lähti talosta aikaisin aamulla.", "Kukaan ei nähnyt, minne hän meni."]


def init_data(user_id=OWNER, auth_date=None, token=TOKEN, signed=True) -> str:
    """initData as Telegram signs it (the algorithm aiogram checks);
    user_id=None leaves the user out, signed=False the hash."""
    auth_date = auth_date or datetime.now(UTC)
    fields = {"auth_date": str(int(auth_date.timestamp())), "query_id": "AAH"}
    if user_id is not None:
        fields["user"] = json.dumps({"id": user_id, "first_name": "Test"})
    if signed:
        check = "\n".join(f"{k}={v}" for k, v in sorted(fields.items()))
        secret = hmac.new(b"WebAppData", token.encode(), hashlib.sha256).digest()
        fields["hash"] = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
    return urlencode(fields)


def header(**kwargs) -> dict[str, str]:
    return {"Authorization": "tma " + init_data(**kwargs)}


# --- reader/auth.py ---------------------------------------------------------------


def check(value, token=TOKEN):
    return user_id_from_header(value, token, {OWNER}, timedelta(hours=24))


def ahead(minutes: int) -> datetime:
    return datetime.now(UTC) + timedelta(minutes=minutes)


def test_valid_init_data_gives_the_user():
    assert check("tma " + init_data()) == OWNER
    # A phone's clock a few minutes ahead is no reason to refuse.
    assert check("tma " + init_data(auth_date=ahead(4))) == OWNER


@pytest.mark.parametrize(
    ("make_value", "reason", "token"),
    [
        (lambda: None, "missing", TOKEN),
        (lambda: init_data(), "missing", TOKEN),  # no "tma " scheme
        (lambda: "tma " + init_data(token="999:OTHER"), "bad_signature", TOKEN),
        (lambda: "tma " + init_data().replace("Test", "Evil"), "bad_signature", TOKEN),
        (lambda: "tma " + init_data(signed=False), "bad_signature", TOKEN),
        (lambda: "tma " + init_data(user_id=None), "no_user", TOKEN),
        (lambda: "tma " + init_data(user_id=STRANGER), "not_whitelisted", TOKEN),
        (lambda: "tma " + init_data(auth_date=ahead(-25 * 60)), "expired", TOKEN),
        # Beyond any clock skew.
        (lambda: "tma " + init_data(auth_date=ahead(6)), "from_future", TOKEN),
        # With an empty token the HMAC key is public: such initData is forgeable.
        (lambda: "tma " + init_data(token=""), "no_bot_token", ""),
    ],
    ids=[
        "none",
        "no-scheme",
        "other-token",
        "tampered",
        "no-hash",
        "no-user",
        "stranger",
        "expired",
        "future",
        "empty-token",
    ],
)
def test_refused_init_data(make_value, reason, token):
    # Built when the test runs, not at collection: "future" must still be
    # ahead of the clock after a long run.
    with pytest.raises(AuthError, match=reason):
        check(make_value(), token)


def test_the_readers_breaker_has_its_own_default_limits():
    """150 OpenAI calls in 10 minutes and 400 a day: the reader's own
    limits from Settings' defaults (the bot's breaker stops at 60)."""
    app = make_app(MagicMock(), make_settings(bot_token=TOKEN), MagicMock())
    breaker = app[READER_BREAKERS].for_user(1)
    start = datetime(2026, 11, 23, 12, 0, tzinfo=UTC)
    for _ in range(150):
        breaker.check(start)
    with pytest.raises(CircuitOpenError) as tripped:
        breaker.check(start)
    assert not isinstance(tripped.value, BudgetExceededError)

    later = start + timedelta(minutes=10, seconds=1)
    for _ in range(150):
        breaker.check(later)
    latest = later + timedelta(minutes=10, seconds=1)
    for _ in range(100):
        breaker.check(latest)
    with pytest.raises(BudgetExceededError):
        breaker.check(latest)


# --- tokenization -----------------------------------------------------------------


def test_split_words_puts_exactly_the_fst_words_at_odd_indices():
    text = "– Mä oon EU:n Moskova-joella, eikö? Hän sanoi: ”Kyllä.”"
    pieces = split_words(text)
    assert pieces[1::2] == words(text)
    assert "".join(pieces) == text


# --- reader/app.py ----------------------------------------------------------------


@pytest.fixture
async def book_id(session_factory):
    """A three-chapter book of OWNER's with chapter 1 translated."""
    async with session_factory() as session:
        book = await store_book(session, OWNER, "Kirja", BOOK_TEXT, split_book(BOOK_TEXT))
        await session.execute(
            update(BookChapter)
            .where(BookChapter.book_id == book.id, BookChapter.number == 1)
            .values(status=ChapterStatus.done, fi_paragraphs=FI)
        )
        await session.commit()
        return book.id


@pytest.fixture
def translator():
    return MagicMock()


@pytest.fixture
async def client(session_factory, translator):
    settings = make_settings(bot_token=TOKEN, whitelist_user_ids=str(OWNER))
    async with TestClient(TestServer(make_app(session_factory, settings, translator))) as client:
        yield client


async def chapter(session_factory, book_id, number) -> BookChapter:
    async with session_factory() as session:
        return await chapter_by_number(session, book_id, number)


async def test_every_api_route_needs_init_data(client):
    """Walks the router: a route added later is checked without being listed."""
    routes = [
        (route.method, re.sub(r"\{[^}]+\}", "x", route.resource.canonical))
        for route in client.server.app.router.routes()
        if route.resource is not None and route.resource.canonical.startswith("/api/")
    ]
    assert len({path for _, path in routes}) >= 25  # the whole API, not a part of it
    refused = [{}, header(user_id=STRANGER), {"Authorization": "tma hash=forged"}]
    for method, path in routes:
        for headers in refused:
            r = await client.request(method, path, json={}, headers=headers)
            assert r.status == 401, (method, path, headers)


async def test_books_list_chapter_statuses_without_text(client, book_id):
    response = await client.get("/api/books", headers=header())
    assert response.status == 200
    data = await response.json()
    [book] = data["books"]
    assert book["title"] == "Kirja"
    assert [(c["number"], c["status"]) for c in book["chapters"]] == [
        (1, "done"),
        (2, "pending"),
        (3, "pending"),
    ]
    assert "ушёл" not in json.dumps(data, ensure_ascii=False)


async def test_books_of_other_users_are_not_listed(client, session_factory, book_id):
    async with session_factory() as session:
        await store_book(session, STRANGER, "Muu", BOOK_TEXT + "!", split_book(BOOK_TEXT))
        await session.commit()
    data = await (await client.get("/api/books", headers=header())).json()
    assert [b["title"] for b in data["books"]] == ["Kirja"]


async def test_opening_a_chapter_returns_words_and_queues_the_next(
    client, session_factory, book_id, translator
):
    first = await chapter(session_factory, book_id, 1)
    response = await client.get(f"/api/chapters/{first.id}", headers=header())
    assert response.status == 200
    data = await response.json()
    assert data["paragraphs"] == [split_words(p) for p in FI]
    book = data["book"]
    assert {k: book[k] for k in ("id", "title", "kind", "source_lang")} == {
        "id": book_id,
        "title": "Kirja",
        "kind": "book",
        "source_lang": "ru",
    }
    assert isinstance(book["folder_id"], str)
    assert data["prev"] is None
    assert data["next"]["number"] == 2
    assert data["next"]["status"] == "queued"

    assert (await chapter(session_factory, book_id, 1)).opened_at is not None
    assert (await chapter(session_factory, book_id, 2)).status is ChapterStatus.queued
    translator.wake.assert_called_once()
    # Reopening queues nothing new: the translator is not woken again.
    assert (await client.get(f"/api/chapters/{first.id}", headers=header())).status == 200
    translator.wake.assert_called_once()


async def test_untranslated_chapter_is_refused(client, session_factory, book_id, translator):
    second = await chapter(session_factory, book_id, 2)
    response = await client.get(f"/api/chapters/{second.id}", headers=header())
    assert response.status == 409
    assert (await chapter(session_factory, book_id, 3)).status is ChapterStatus.pending
    translator.wake.assert_not_called()


async def test_someone_elses_chapter_looks_missing(session_factory, book_id, translator):
    settings = make_settings(bot_token=TOKEN, whitelist_user_ids=f"{OWNER},{STRANGER}")
    first = await chapter(session_factory, book_id, 1)
    async with TestClient(TestServer(make_app(session_factory, settings, translator))) as client:
        response = await client.get(f"/api/chapters/{first.id}", headers=header(user_id=STRANGER))
        assert response.status == 404
        missing = await client.get("/api/chapters/nope", headers=header(user_id=STRANGER))
        assert missing.status == 404
    assert (await chapter(session_factory, book_id, 1)).opened_at is None


async def test_logs_carry_neither_init_data_nor_book_text(client, session_factory, book_id, caplog):
    caplog.set_level(logging.DEBUG)
    first = await chapter(session_factory, book_id, 1)
    signed = header()
    await client.get(f"/api/chapters/{first.id}", headers=signed)
    await client.get("/api/books", headers={"Authorization": "tma hash=forged"})

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "event=reader.request" in logged
    assert "event=reader.auth_failed reason=bad_signature" in logged
    assert f"user_id={OWNER}" in logged
    assert signed["Authorization"].split("hash=")[-1] not in logged
    assert "forged" not in logged
    assert "talosta" not in logged


# --- the word and phrase endpoints: one matrix of refusals ----------------------------

# Whatever the endpoint, the chapter check, a missing key, the breaker and an
# OpenAI failure answer alike: one server per condition, a loop over the
# endpoints. Each endpoint's own file tests what it does when all goes well.

WORD_PATHS = ("/api/lookup", "/api/lemma", "/api/cards", "/api/tts")
PHRASE_PATHS = ("/api/phrase", "/api/phrase/cards", "/api/phrase/tts")


def word_body(chapter_id) -> dict:
    return {"chapter_id": chapter_id, "paragraph": 0, "token": 2}  # "talossa"


def phrase_body(chapter_id) -> dict:
    return {"chapter_id": chapter_id, "paragraph": 0, "start": 1, "end": 2}  # "oon talossa"


@pytest.fixture
async def chapters(session_factory):
    """OWNER's book (chapter 1 translated, 2 not), a stranger's book, and
    OWNER's word "n" with a card due, for 🔊 in learning and on the word screen."""
    # Imported here: test_reader_lookup imports this module.
    from test_reader_lookup import make_book

    _, done, pending = await make_book(session_factory)
    _, theirs, _ = await make_book(session_factory, user_id=STRANGER, title="Toinen")
    async with session_factory() as session:
        session.add(Deck(id="d", user_id=OWNER, name="Общая"))
        await session.flush()
        session.add(
            Note(
                id="n",
                user_id=OWNER,
                deck_id="d",
                lemma="talo",
                translation_ru="дом",
                example_fi="Talo on iso.",
                example_ru="Дом большой.",
                kind=NoteKind.word,
                meta={},
            )
        )
        await session.flush()
        session.add(
            Card(
                id="c",
                note_id="n",
                user_id=OWNER,
                type=CardType.recognition,
                due=datetime.now(UTC) - timedelta(days=1),
            )
        )
        await session.commit()
    return SimpleNamespace(done=done, pending=pending, theirs=theirs)


def speech_client(error: Exception | None = None):
    """A TTS client whose every call raises `error` (by default: the test
    fails if it is called at all)."""
    tts = stand_in_tts()
    tts.audio.speech.create = AsyncMock(side_effect=error or AssertionError("unexpected TTS"))
    return tts


async def ask_everything_that_needs_openai(client, chapter_id) -> list[tuple[str, object]]:
    """(path, response) of every request that calls OpenAI: the word and
    phrase endpoints but /api/lemma, and the 🔊 of learning and of a word."""
    start = await client.post(
        "/api/learn/start", json={"deck_id": None, "side": "fi"}, headers=header()
    )
    learn = await start.json()
    requests = [(path, word_body(chapter_id)) for path in WORD_PATHS if path != "/api/lemma"]
    requests += [(path, phrase_body(chapter_id)) for path in PHRASE_PATHS]
    requests += [
        ("/api/learn/tts", {"session": learn["session"], "card_id": learn["card"]["id"]}),
        ("/api/notes/n/tts", {"what": "lemma"}),
    ]
    return [(path, await client.post(path, json=body, headers=header())) for path, body in requests]


async def test_a_chapter_not_yours_or_not_translated_is_refused_everywhere(
    session_factory, chapters, tmp_path
):
    fake, tts = FakeOpenAI({}), speech_client()
    app = build_app(session_factory, tmp_path, client=fake, tts=tts)
    async with TestClient(TestServer(app)) as client:
        for path in WORD_PATHS + PHRASE_PATHS:
            body = phrase_body if path in PHRASE_PATHS else word_body
            for chapter_id, status in (
                (chapters.theirs, 404),
                ("no-such-chapter", 404),
                (chapters.pending, 409),
            ):
                r = await client.post(path, json=body(chapter_id), headers=header())
                assert r.status == status, (path, chapter_id)
    assert fake.requests == []
    tts.audio.speech.create.assert_not_called()


async def test_without_an_openai_key_it_is_503_no_openai_and_learning_works(
    session_factory, chapters, tmp_path
):
    fake, tts = FakeOpenAI({}), speech_client()
    app = build_app(session_factory, tmp_path, client=fake, tts=tts, openai_api_key="")
    app[WARMUP].maybe_start = MagicMock()
    async with TestClient(TestServer(app)) as client:
        for path, r in await ask_everything_that_needs_openai(client, chapters.done):
            assert (r.status, await r.json()) == (503, {"reason": "no_openai"}), path
        # The body is still checked first.
        r = await client.post("/api/lookup", json={"chapter_id": 1}, headers=header())
        assert r.status == 400
        # What needs no OpenAI works: the chapter, the FST's lemma, learning.
        assert (await client.get(f"/api/chapters/{chapters.done}", headers=header())).status == 200
        r = await client.post("/api/lemma", json=word_body(chapters.done), headers=header())
        assert r.status == 200
        assert (await client.get("/api/learn/decks", headers=header())).status == 200
        start = await client.post(
            "/api/learn/start", json={"deck_id": None, "side": "mix"}, headers=header()
        )
        learn = await start.json()
        review = {"session": learn["session"], "card_id": learn["card"]["id"], "rating": 3}
        assert (await client.post("/api/learn/review", json=review, headers=header())).ok
        undo = {"session": learn["session"]}
        assert (await client.post("/api/learn/undo", json=undo, headers=header())).ok

    assert fake.requests == []
    tts.audio.speech.create.assert_not_called()
    app[WARMUP].maybe_start.assert_not_called()


@pytest.mark.parametrize(
    ("limit", "reason"), [("reader_breaker_max_calls", "rate"), ("reader_daily_max_calls", "daily")]
)
async def test_a_spent_breaker_is_503_before_any_call(
    session_factory, chapters, tmp_path, limit, reason
):
    fake, tts = FakeOpenAI({}), speech_client()
    app = build_app(session_factory, tmp_path, client=fake, tts=tts, **{limit: 1})
    app[READER_BREAKERS].for_user(OWNER).check(datetime.now(UTC))  # the one call is spent
    async with TestClient(TestServer(app)) as client:
        for path, r in await ask_everything_that_needs_openai(client, chapters.done):
            assert (r.status, await r.json()) == (503, {"reason": reason}), path
    assert fake.requests == []
    tts.audio.speech.create.assert_not_called()


async def test_an_openai_failure_is_502(session_factory, chapters, tmp_path):
    """Any OpenAIError: the handlers catch the base class (connection
    errors and API status errors alike)."""
    error = openai.APIConnectionError(request=SimpleNamespace())
    fake, tts = FakeOpenAI({}, error=error), speech_client(error)
    app = build_app(session_factory, tmp_path, client=fake, tts=tts)
    async with TestClient(TestServer(app)) as client:
        for path, r in await ask_everything_that_needs_openai(client, chapters.done):
            assert (r.status, await r.json()) == (502, {"reason": "openai"}), path
