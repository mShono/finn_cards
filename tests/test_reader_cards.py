"""POST /api/cards (plan 2026-11-20-kirjakaveri-reader, "П4"): ➕ saves the
tapped word to the chapter's deck, through a real aiohttp test server. The
FST is real; OpenAI is a fake answering the lookup and the excerpt. The
book is test_reader_lookup's made-up one."""

# The database fixture comes from test_reader_lookup; tests naming it as a
# parameter "redefine" the import for ruff.

import asyncio
import logging
from unittest.mock import MagicMock

import jsonschema
import pytest
from aiohttp.test_utils import TestClient, TestServer
from conftest import log_fields
from reader_helpers import FakeOpenAI, build_app, holders, until
from sqlalchemy import func, select
from test_reader import OWNER, header
from test_reader_lookup import (
    ANSWERS,
    KAUKANA,
    MA,
    TALOSSA,
    api_error,
    make_book,
)
from test_reader_phrase import ON_KAUKANA, phrase_openai

from kielikaveri.db.models import Card, Deck, Note
from kielikaveri.reader.app import CARD_LOCKS, DECK_LOCKS, LOOKUP_LOCKS
from kielikaveri.reader.excerpt import EXCERPT_SCHEMA_NAME
from kielikaveri.reader.lookup import LOOKUP_SCHEMA_NAME

# Verbatim pieces of test_reader_lookup.FI[0] / SOURCE[0] per word.
EXCERPTS = {
    "talossa": {"fragment_fi": "Mä oon talossa", "fragment_ru": "Я в доме"},
    "Mä": {"fragment_fi": "Mä oon talossa", "fragment_ru": "Я в доме"},
    "kaukana": {"fragment_fi": "Pavlivka on kaukana", "fragment_ru": "Павловка далеко"},
}


def cards_openai(*, error: Exception | None = None, excerpts=None) -> FakeOpenAI:
    """The lookup and the excerpt, answered by the word they are sent; any
    other call (the lemma or forms settling) is a test failure here."""
    excerpts = excerpts or EXCERPTS
    return FakeOpenAI(
        {
            LOOKUP_SCHEMA_NAME: lambda p: ANSWERS[p["word"]],
            EXCERPT_SCHEMA_NAME: lambda p: excerpts[p["word"]],
        },
        error=error,
    )


@pytest.fixture
async def book(session_factory):
    return await make_book(session_factory)


@pytest.fixture
def fake():
    return cards_openai()


@pytest.fixture
async def client(session_factory, fake, tmp_path):
    async with TestClient(TestServer(build_app(session_factory, tmp_path, client=fake))) as client:
        yield client


def body(chapter_id, paragraph=0, token=TALOSSA) -> dict:
    return {"chapter_id": chapter_id, "paragraph": paragraph, "token": token}


async def plus(client, payload, **header_kwargs):
    return await client.post("/api/cards", json=payload, headers=header(**header_kwargs))


async def all_notes(session_factory) -> list[Note]:
    async with session_factory() as session:
        return list((await session.scalars(select(Note))).all())


# --- 200 ---------------------------------------------------------------------------


async def test_plus_saves_the_word_to_the_chapter_deck(client, book, fake, session_factory):
    _, chapter_id, _ = book

    r = await plus(client, body(chapter_id))

    assert r.status == 200
    assert await r.json() == {"status": "saved", "deck": "Kirja - гл.1"}
    [note] = await all_notes(session_factory)
    assert (note.lemma, note.pos, note.translation_ru) == ("talo", "substantiivi", "дом")
    assert note.example_fi == "Mä oon talossa."
    assert note.example_ru == "Я в доме."
    assert note.meta["origin"] == "text"
    assert note.meta["forms_source"] == "fst"
    assert "puhekieli" not in note.meta
    async with session_factory() as session:
        deck = await session.get(Deck, note.deck_id)
        assert deck.chapter_id == chapter_id
        assert deck.user_id == OWNER
        # Learning makes the cards (sync_user_card_types), as for /add.
        assert await session.scalar(select(func.count()).select_from(Card)) == 0
    assert len(fake.calls(LOOKUP_SCHEMA_NAME)) == 1
    assert len(fake.calls(EXCERPT_SCHEMA_NAME)) == 1


async def test_the_word_comes_from_the_database_not_the_client(client, book, session_factory):
    _, chapter_id, _ = book
    payload = {**body(chapter_id), "lemma": "huijaus", "translation_ru": "обман"}

    assert (await plus(client, payload)).status == 200

    [note] = await all_notes(session_factory)
    assert (note.lemma, note.translation_ru) == ("talo", "дом")


async def test_a_second_plus_is_a_duplicate_without_another_call(
    client, book, fake, session_factory
):
    _, chapter_id, _ = book
    await plus(client, body(chapter_id))

    r = await plus(client, body(chapter_id))

    assert await r.json() == {"status": "duplicate", "deck": "Kirja - гл.1"}
    assert len(await all_notes(session_factory)) == 1
    # Neither the lookup (cached) nor the excerpt (a duplicate needs none).
    assert len(fake.calls(LOOKUP_SCHEMA_NAME)) == 1
    assert len(fake.calls(EXCERPT_SCHEMA_NAME)) == 1


async def test_double_plus_makes_one_card(session_factory, book, tmp_path):
    _, chapter_id, _ = book
    fake = cards_openai()
    gate = fake.hold()
    app = build_app(session_factory, tmp_path, client=fake)
    async with TestClient(TestServer(app)) as client:
        taps = [asyncio.create_task(plus(client, body(chapter_id))) for _ in range(2)]
        # One ➕ is at the model, the other waits for the word's card lock.
        await until(lambda: holders(app[CARD_LOCKS]) == 2)
        gate.set()
        first, second = await asyncio.gather(*taps)
        statuses = sorted([(await first.json())["status"], (await second.json())["status"]])

    assert statuses == ["duplicate", "saved"]
    assert len(await all_notes(session_factory)) == 1
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(Deck)) == 1
    assert len(fake.calls(LOOKUP_SCHEMA_NAME)) == 1
    assert len(app[CARD_LOCKS]) == 0
    assert len(app[LOOKUP_LOCKS]) == 0


async def test_puhekieli_gets_the_literary_lemma_and_meta(client, book, session_factory):
    _, chapter_id, _ = book

    r = await plus(client, body(chapter_id, token=MA))

    assert (await r.json())["status"] == "saved"
    [note] = await all_notes(session_factory)
    assert note.lemma == "minä"
    assert note.meta["puhekieli"] == "Mä"


async def test_deleting_the_chapter_deck_during_a_plus_waits_for_it(
    session_factory, book, tmp_path
):
    # 🗂 deleting the chapter's deck while ➕ is in its LLM calls: the
    # delete waits on the deck's lock, so the INSERT never meets a deck
    # that is gone (a foreign key error, a 500).
    _, chapter_id, _ = book
    started, release = asyncio.Event(), asyncio.Event()

    class HeldExcerpt(FakeOpenAI):
        def __init__(self):
            super().__init__(cards_openai().answers)

        async def _create(self, **kwargs):
            if kwargs["text"]["format"]["name"] == EXCERPT_SCHEMA_NAME and not started.is_set():
                started.set()
                await release.wait()
            return await super()._create(**kwargs)

    app = build_app(session_factory, tmp_path, client=HeldExcerpt())
    async with TestClient(TestServer(app)) as client:
        plus_task = asyncio.create_task(plus(client, body(chapter_id)))
        await started.wait()
        async with session_factory() as session:
            deck_id = await session.scalar(select(Deck.id).where(Deck.chapter_id == chapter_id))
        delete_task = asyncio.create_task(client.delete(f"/api/decks/{deck_id}", headers=header()))
        # The delete is in and waits for the deck's lock that ➕ holds.
        await until(lambda: holders(app[DECK_LOCKS]) == 2)
        assert not delete_task.done()
        release.set()
        saved, deleted = await asyncio.gather(plus_task, delete_task)

        assert (saved.status, (await saved.json())["status"]) == (200, "saved")
        assert (deleted.status, await deleted.json()) == (200, {"deleted_notes": 1})
        assert await all_notes(session_factory) == []

        # The next ➕ makes the chapter's deck again, empty but for it.
        r = await plus(client, body(chapter_id, token=KAUKANA))
        assert (await r.json())["status"] == "saved"
    async with session_factory() as session:
        decks = (await session.scalars(select(Deck))).all()
    assert [(d.chapter_id, d.id != deck_id) for d in decks] == [(chapter_id, True)]


async def test_words_and_phrases_of_one_chapter_share_its_deck(session_factory, book, tmp_path):
    _, chapter_id, _ = book
    fake = FakeOpenAI({**cards_openai().answers, **phrase_openai().answers})
    async with TestClient(TestServer(build_app(session_factory, tmp_path, client=fake))) as client:
        await plus(client, body(chapter_id, token=TALOSSA))
        await plus(client, body(chapter_id, token=KAUKANA))
        phrase = {"chapter_id": chapter_id, **ON_KAUKANA}
        r = await client.post("/api/phrase/cards", json=phrase, headers=header())
        assert r.status == 200

    notes = await all_notes(session_factory)
    assert len(notes) == 3
    assert len({n.deck_id for n in notes}) == 1


# --- errors ------------------------------------------------------------------------


async def test_missing_word_is_422(client, book, fake):
    _, chapter_id, _ = book
    r = await plus(client, body(chapter_id, token=500))
    assert r.status == 422
    assert fake.requests == []


async def test_a_breaker_tripping_at_the_excerpt_saves_nothing(session_factory, book, tmp_path):
    """➕ makes two calls: the lookup gets through, the excerpt does not -
    503 and no half-made note (a spent breaker - tests/test_reader.py)."""
    _, chapter_id, _ = book
    fake = cards_openai()
    app = build_app(session_factory, tmp_path, client=fake, reader_breaker_max_calls=1)
    async with TestClient(TestServer(app)) as client:
        r = await plus(client, body(chapter_id))
        assert (r.status, await r.json()) == (503, {"reason": "rate"})
    assert len(fake.calls(LOOKUP_SCHEMA_NAME)) == 1
    assert await all_notes(session_factory) == []


class _Invalid:
    def validate(self, note):
        raise jsonschema.ValidationError(f"{note['lemma']!r} is bad: {note['example_fi']}")


async def test_a_card_that_cannot_be_built_is_422_save_failed(
    client,
    book,
    session_factory,
    monkeypatch,
):
    _, chapter_id, _ = book
    monkeypatch.setattr("kielikaveri.cards_save.load_validator", lambda: _Invalid())

    r = await plus(client, body(chapter_id))

    assert r.status == 422
    assert await r.json() == {"reason": "save_failed"}
    assert await all_notes(session_factory) == []


# --- logs ----------------------------------------------------------------------------

BOOK_TEXT_PIECES = [
    "talossa",
    "talo",
    "Mä",
    "minä",
    "oon",
    "sanoi",
    "kaukana",
    "Pavlivka",
    "доме",
    "сказал",
    "Павловка",
    "дом",
    "далеко",
]


@pytest.fixture
def debug_logs(caplog):
    caplog.set_level(logging.DEBUG)
    logging.getLogger("aiosqlite").setLevel(logging.INFO)
    return caplog


async def test_logs_never_carry_book_text(session_factory, book, tmp_path, debug_logs, monkeypatch):
    _, chapter_id, _ = book
    fake = cards_openai()
    async with TestClient(TestServer(build_app(session_factory, tmp_path, client=fake))) as client:
        assert (await plus(client, body(chapter_id, token=TALOSSA))).status == 200
        assert (await plus(client, body(chapter_id, token=TALOSSA))).status == 200
        assert (await plus(client, body(chapter_id, token=MA))).status == 200
        # A schema failure: cards_save logs it with a traceback whose
        # message quotes the note.
        monkeypatch.setattr("kielikaveri.cards_save.load_validator", lambda: _Invalid())
        assert (await plus(client, body(chapter_id, token=KAUKANA))).status == 422

        # Something unexpected, its message quoting the word.
        async def explode(*args, **kwargs):
            raise RuntimeError("talossa: '– Mä oon talossa, hän sanoi.' Я в доме")

        monkeypatch.setattr("kielikaveri.reader.cards.store_note", explode)
        monkeypatch.setattr("kielikaveri.cards_save.load_validator", lambda: MagicMock())
        async with session_factory() as session:
            await session.execute(Note.__table__.delete())
            await session.commit()
        assert (await plus(client, body(chapter_id, token=TALOSSA))).status == 500
    # An OpenAI error quoting the request.
    fake.error = api_error("Invalid input: 'kaukana' in 'Pavlivka on kaukana.'")
    async with TestClient(TestServer(build_app(session_factory, tmp_path, client=fake))) as client:
        async with session_factory() as session:
            await session.execute(Note.__table__.delete())
            await session.commit()
        assert (await plus(client, body(chapter_id, token=1))).status == 502

    text = debug_logs.text
    assert "event=reader.card " in text
    assert "event=reader.card_failed" in text
    for piece in BOOK_TEXT_PIECES:
        assert piece not in text, piece


async def test_card_log_line_has_ids_status_and_tokens(client, book, debug_logs):
    _, chapter_id, _ = book
    await plus(client, body(chapter_id))
    await plus(client, body(chapter_id))

    lines = [
        log_fields(r.getMessage())
        for r in debug_logs.records
        if r.getMessage().startswith("event=reader.card ")
    ]
    assert [line["status"] for line in lines] == ["saved", "duplicate"]
    first, second = lines
    assert first["chapter_id"] == chapter_id
    assert (first["paragraph"], first["token"]) == ("0", str(TALOSSA))
    # The lookup's tokens and the excerpt's.
    assert (first["input_tokens"], first["output_tokens"]) == ("600", "80")
    assert (second["input_tokens"], second["output_tokens"]) == ("0", "0")
    assert "duration_ms" in first
