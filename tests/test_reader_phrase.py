"""POST /api/phrase, /api/phrase/cards and /api/phrase/tts (plan
2026-11-20-kirjakaveri-reader, "П9"): a phrase of 2-4 words explained,
saved as a kind="pattern" card and spoken, through a real aiohttp test
server. The FST is real; OpenAI is a fake. The book is test_reader_lookup's
made-up one."""

# The database fixtures come from test_reader_lookup; tests naming them as
# parameters "redefine" the imports for ruff.
# ruff: noqa: F811

import asyncio
import json
import wave
from datetime import UTC, datetime
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import openai
import pytest
from aiohttp.test_utils import TestClient, TestServer
from bot_helpers import make_settings
from conftest import log_fields
from sqlalchemy import func, select
from test_reader import OWNER, STRANGER, TOKEN, header
from test_reader_lookup import (  # noqa: F401 - fixtures among them
    api_error,
    book,
    debug_logs,
    make_book,
    session_factory,
)
from test_reader_tts import FakeTTS

from kielikaveri.db.models import Card, CardType, Deck, LookupCache, Note, NoteKind
from kielikaveri.import_cards import load_validator
from kielikaveri.learn_core import card_view
from kielikaveri.reader.app import LOOKUP_CLIENT, TTS_CLIENT, make_app
from kielikaveri.reader.lookup import MARK_CLOSE, MARK_OPEN
from kielikaveri.reader.phrase import PHRASE_SCHEMA, PHRASE_SCHEMA_NAME
from kielikaveri.srs.graduation import ensure_card_types, sync_user_card_types

# test_reader_lookup.FI[0]: "– Mä oon talossa, hän sanoi. Pavlivka on kaukana."
# words: Mä0 oon1 talossa2 hän3 sanoi4 | Pavlivka5 on6 kaukana7
# FI[1]: "Kukaan ei nähnyt häntä." - Kukaan0 ei1 nähnyt2 häntä3
ANSWERS = {
    "oon talossa": {
        "phrase_fi": "olla talossa",
        "is_idiom": False,
        "translation_ru": "быть в доме",
        "source_sentences": [0],
    },
    "on kaukana": {
        "phrase_fi": "olla  kaukana ",
        "is_idiom": True,
        "translation_ru": "быть далеко",
        "source_sentences": [1],
    },
    # A made-up form (the FST knows no "riensiä"): flagged, not refused.
    "ei nähnyt häntä": {
        "phrase_fi": "ei nähdä riensiä",
        "is_idiom": False,
        "translation_ru": "не видеть его",
        "source_sentences": [7],
    },
}
OON_TALOSSA = {"paragraph": 0, "start": 1, "end": 2}
ON_KAUKANA = {"paragraph": 0, "start": 6, "end": 7}
EI_NAHNYT = {"paragraph": 1, "start": 1, "end": 3}
# Book text and answers, none of which may reach the logs.
TEXT_PIECES = [
    "oon talossa",
    "talossa",
    "kaukana",
    "nähnyt",
    "olla",
    "nähdä",
    "riensiä",
    "быть",
    "доме",
    "видеть",
    "сказал",
]


def _response(answer: dict | None, text: str | None = None):
    return SimpleNamespace(
        output_text=text if text is not None else json.dumps(answer, ensure_ascii=False),
        output=[],
        usage=SimpleNamespace(input_tokens=250, output_tokens=30, total_tokens=280),
    )


class FakeOpenAI:
    """Answers the phrase call by the phrase it is sent; any other call is a
    test failure here (a pattern needs no lemma, forms or excerpt)."""

    def __init__(self, delay: float = 0.0, error: Exception | None = None, text=None):
        self.delay = delay
        self.error = error
        self.text = text
        self.requests: list[dict] = []
        self.responses = SimpleNamespace(create=self._create)
        self.models = SimpleNamespace(retrieve=AsyncMock())
        self.close = AsyncMock()

    async def _create(self, **kwargs):
        self.requests.append(kwargs)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        assert kwargs["text"]["format"]["name"] == PHRASE_SCHEMA_NAME
        if self.text is not None:
            return _response(None, self.text)
        return _response(ANSWERS[json.loads(kwargs["input"])["phrase"]])


def build_app(session_factory, fake, tmp_path, tts=None, **overrides):
    settings = make_settings(
        bot_token=TOKEN,
        whitelist_user_ids=str(OWNER),
        reader_tts_cache_dir=str(tmp_path / "tts"),
        **overrides,
    )
    app = make_app(session_factory, settings, MagicMock())
    app[LOOKUP_CLIENT] = fake
    if tts is None:
        tts = MagicMock()
        tts.close = AsyncMock()
    app[TTS_CLIENT] = tts
    return app


@pytest.fixture
def fake():
    return FakeOpenAI()


@pytest.fixture
def tts():
    return FakeTTS()


@pytest.fixture
async def client(session_factory, fake, tmp_path, tts):
    app = build_app(session_factory, fake, tmp_path, tts)
    async with TestClient(TestServer(app)) as client:
        yield client


def address(chapter_id, where=None) -> dict:
    return {"chapter_id": chapter_id, **(where or OON_TALOSSA)}


async def post(client, path, payload, **header_kwargs):
    return await client.post(path, json=payload, headers=header(**header_kwargs))


async def all_notes(session_factory) -> list[Note]:
    async with session_factory() as session:
        return list((await session.scalars(select(Note))).all())


# --- /api/phrase -------------------------------------------------------------------


async def test_phrase_answers_the_contract(client, book, fake):
    _, chapter_id, _ = book

    r = await post(client, "/api/phrase", address(chapter_id))

    assert r.status == 200
    assert r.headers["Cache-Control"] == "no-store"
    assert await r.json() == {
        "phrase_fi": "olla talossa",
        "surface": "oon talossa",
        "translation_ru": "быть в доме",
        "is_idiom": False,
        "sentence_ru": "— Я в доме, — сказал он.",
        "unknown_words": [],
        "in_deck": False,
    }


async def test_the_model_gets_the_marked_range_and_the_numbered_original(client, book, fake):
    _, chapter_id, _ = book

    await post(client, "/api/phrase", address(chapter_id))

    (request,) = fake.requests
    assert request["text"]["format"] == {
        "type": "json_schema",
        "name": "reader_phrase",
        "schema": PHRASE_SCHEMA,
        "strict": True,
    }
    assert "jostakin" in request["instructions"]
    assert json.loads(request["input"]) == {
        "sentence_fi": f"– Mä {MARK_OPEN}oon talossa{MARK_CLOSE}, hän sanoi.",
        "phrase": "oon talossa",
        "original_sentences": [
            {"n": 0, "ru": "— Я в доме, — сказал он."},
            {"n": 1, "ru": "Павловка далеко."},
        ],
    }


async def test_the_phrase_comes_from_the_database_not_the_client(client, book, fake):
    _, chapter_id, _ = book
    payload = {**address(chapter_id), "surface": "hakea", "phrase_fi": "hakea", "text": "x"}

    r = await post(client, "/api/phrase", payload)

    assert (await r.json())["surface"] == "oon talossa"
    assert json.loads(fake.requests[0]["input"])["phrase"] == "oon talossa"


async def test_the_answer_is_cleaned_of_extra_spaces(client, book):
    _, chapter_id, _ = book
    r = await post(client, "/api/phrase", address(chapter_id, ON_KAUKANA))
    body = await r.json()
    assert body["phrase_fi"] == "olla kaukana"
    assert body["is_idiom"] is True
    assert body["sentence_ru"] == "Павловка далеко."


async def test_words_the_fst_does_not_know_are_flagged_not_refused(client, book):
    _, chapter_id, _ = book

    r = await post(client, "/api/phrase", address(chapter_id, EI_NAHNYT))

    assert r.status == 200
    body = await r.json()
    assert body["phrase_fi"] == "ei nähdä riensiä"
    assert body["unknown_words"] == ["riensiä"]
    # Sentence 7 is not there: the whole original paragraph instead.
    assert body["sentence_ru"] == "Никто его не видел."


async def test_a_four_word_phrase_up_to_the_sentence_end_is_fine(session_factory, book, tmp_path):
    _, chapter_id, _ = book
    answer = {**ANSWERS["oon talossa"], "phrase_fi": "kukaan ei nähdä jotakuta"}
    fake = FakeOpenAI(text=json.dumps(answer))
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path))) as client:
        r = await post(
            client, "/api/phrase", address(chapter_id, {"paragraph": 1, "start": 0, "end": 3})
        )
        assert r.status == 200
        body = await r.json()
    assert body["surface"] == "Kukaan ei nähnyt häntä"
    assert body["unknown_words"] == []


async def test_second_request_comes_from_the_cache(client, book, fake, session_factory):
    _, chapter_id, _ = book

    first = await (await post(client, "/api/phrase", address(chapter_id))).json()
    second = await (await post(client, "/api/phrase", address(chapter_id))).json()

    assert first == second
    assert len(fake.requests) == 1
    async with session_factory() as session:
        rows = (await session.scalars(select(LookupCache))).all()
    assert len(rows) == 1
    assert rows[0].chapter_id == chapter_id
    assert rows[0].result["phrase_fi"] == "olla talossa"


async def test_another_range_is_another_call(client, book, fake):
    _, chapter_id, _ = book
    await post(client, "/api/phrase", address(chapter_id))
    await post(client, "/api/phrase", address(chapter_id, ON_KAUKANA))
    assert len(fake.requests) == 2


async def test_two_identical_requests_make_one_call(session_factory, book, tmp_path):
    _, chapter_id, _ = book
    fake = FakeOpenAI(delay=0.2)
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path))) as client:
        first, second = await asyncio.gather(
            post(client, "/api/phrase", address(chapter_id)),
            post(client, "/api/phrase", address(chapter_id)),
        )
        assert first.status == second.status == 200
        assert await first.json() == await second.json()
    assert len(fake.requests) == 1


# --- the range ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (2, 2),  # one word
        (0, 4),  # five words
        (2, 1),  # backwards
        (3, 5),  # across "sanoi. Pavlivka"
        (6, 8),  # past the paragraph's last word
        (40, 41),
    ],
)
async def test_a_bad_range_is_400_bad_range(client, book, fake, start, end):
    _, chapter_id, _ = book
    for path in ("/api/phrase", "/api/phrase/cards", "/api/phrase/tts"):
        r = await post(
            client, path, address(chapter_id, {"paragraph": 0, "start": start, "end": end})
        )
        assert r.status == 400, path
        assert await r.json() == {"reason": "bad_range"}
    assert fake.requests == []


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        "[1, 2]",
        '{"paragraph": 0, "start": 1, "end": 2}',
        '{"chapter_id": 5, "paragraph": 0, "start": 1, "end": 2}',
        '{"chapter_id": "c", "paragraph": -1, "start": 1, "end": 2}',
        '{"chapter_id": "c", "paragraph": 0, "start": "1", "end": 2}',
        '{"chapter_id": "c", "paragraph": 0, "start": 1, "end": true}',
        '{"chapter_id": "c", "paragraph": 0, "start": 1}',
        '{"chapter_id": "c", "paragraph": 0, "token": 1}',
    ],
)
async def test_bad_body_is_400(client, book, fake, payload):
    for path in ("/api/phrase", "/api/phrase/cards", "/api/phrase/tts"):
        r = await client.post(path, data=payload, headers=header())
        assert r.status == 400, path
    assert fake.requests == []


async def test_without_init_data_it_is_401(client, book, fake):
    _, chapter_id, _ = book
    for path in ("/api/phrase", "/api/phrase/cards", "/api/phrase/tts"):
        assert (await client.post(path, json=address(chapter_id))).status == 401
        r = await post(client, path, address(chapter_id), user_id=STRANGER)
        assert r.status == 401
    assert fake.requests == []


async def test_someone_elses_chapter_is_404(client, book, fake, session_factory):
    _, theirs, _ = await make_book(session_factory, user_id=STRANGER, title="Toinen")
    for path in ("/api/phrase", "/api/phrase/cards", "/api/phrase/tts"):
        assert (await post(client, path, address(theirs))).status == 404
        assert (await post(client, path, address("no-such-chapter"))).status == 404
    assert fake.requests == []
    assert await all_notes(session_factory) == []


async def test_untranslated_chapter_is_409(client, book, fake):
    _, _, pending = book
    for path in ("/api/phrase", "/api/phrase/cards", "/api/phrase/tts"):
        assert (await post(client, path, address(pending))).status == 409
    assert fake.requests == []


@pytest.mark.parametrize("paragraph", [2, 3, 99])
async def test_missing_paragraph_or_original_is_422(client, book, fake, paragraph):
    # FI[2] has no original; 3 and 99 are not there.
    _, chapter_id, _ = book
    where = {"paragraph": paragraph, "start": 0, "end": 1}
    for path in ("/api/phrase", "/api/phrase/cards", "/api/phrase/tts"):
        assert (await post(client, path, address(chapter_id, where))).status == 422
    assert fake.requests == []


# --- failures ----------------------------------------------------------------------


async def test_without_an_openai_key_it_is_503_no_openai(session_factory, book, tmp_path, fake):
    _, chapter_id, _ = book
    app = build_app(session_factory, fake, tmp_path, openai_api_key="")
    async with TestClient(TestServer(app)) as client:
        for path in ("/api/phrase", "/api/phrase/cards", "/api/phrase/tts"):
            r = await post(client, path, address(chapter_id))
            assert r.status == 503, path
            assert await r.json() == {"reason": "no_openai"}
    assert fake.requests == []


@pytest.mark.parametrize(
    ("limit", "reason"), [("reader_breaker_max_calls", "rate"), ("reader_daily_max_calls", "daily")]
)
async def test_the_breaker_is_503(session_factory, book, tmp_path, limit, reason):
    _, chapter_id, _ = book
    fake = FakeOpenAI()
    app = build_app(session_factory, fake, tmp_path, **{limit: 1})
    async with TestClient(TestServer(app)) as client:
        assert (await post(client, "/api/phrase", address(chapter_id))).status == 200
        # The one call is spent: the next range is refused before OpenAI.
        for path in ("/api/phrase", "/api/phrase/cards", "/api/phrase/tts"):
            r = await post(client, path, address(chapter_id, ON_KAUKANA))
            assert r.status == 503, path
            assert await r.json() == {"reason": reason}
    assert len(fake.requests) == 1


@pytest.mark.parametrize(
    "error", [openai.APIConnectionError(request=SimpleNamespace()), api_error("bad request")]
)
async def test_openai_error_is_502(session_factory, book, tmp_path, error):
    _, chapter_id, _ = book
    fake = FakeOpenAI(error=error)
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path))) as client:
        for path in ("/api/phrase", "/api/phrase/cards", "/api/phrase/tts"):
            r = await post(client, path, address(chapter_id))
            assert r.status == 502, path
            assert await r.json() == {"reason": "openai"}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        '{"phrase_fi": "olla"}',
        '{"phrase_fi": " ", "is_idiom": false, "translation_ru": "x", "source_sentences": []}',
        '{"phrase_fi": "olla", "is_idiom": "no", "translation_ru": "x", "source_sentences": []}',
    ],
)
async def test_unusable_answer_is_502_and_not_cached(session_factory, book, tmp_path, text):
    _, chapter_id, _ = book
    fake = FakeOpenAI(text=text)
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path))) as client:
        r = await post(client, "/api/phrase", address(chapter_id))
        assert r.status == 502
        assert await r.json() == {"reason": "openai"}
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(LookupCache)) == 0


# --- /api/phrase/cards -------------------------------------------------------------


async def test_plus_saves_a_pattern_note_to_the_chapter_deck(client, book, fake, session_factory):
    _, chapter_id, _ = book

    r = await post(client, "/api/phrase/cards", address(chapter_id))

    assert r.status == 200
    assert await r.json() == {"status": "saved", "deck": "Kirja - гл.1"}
    (note,) = await all_notes(session_factory)
    assert note.kind == NoteKind.pattern
    assert note.lemma == "olla talossa"
    assert note.pos is None
    assert note.translation_ru == "быть в доме"
    assert note.example_fi == "– Mä oon talossa, hän sanoi."
    assert note.example_ru == "— Я в доме, — сказал он."
    assert note.meta == {
        "surface": "oon talossa",
        "phrase_span": [5, 16],
        "is_idiom": False,
        "origin": "reader_phrase",
        "principal_forms": {},
        "forms_source": "llm",
        "forms_verified": False,
    }
    start, end = note.meta["phrase_span"]
    assert note.example_fi[start:end] == "oon talossa"
    async with session_factory() as session:
        deck = await session.get(Deck, note.deck_id)
    assert deck.chapter_id == chapter_id
    # Only the phrase call: a pattern settles no lemma and no forms.
    assert len(fake.requests) == 1


async def test_the_saved_note_passes_the_card_schema(client, book, session_factory):
    _, chapter_id, _ = book
    await post(client, "/api/phrase/cards", address(chapter_id))
    (note,) = await all_notes(session_factory)
    load_validator().validate(
        {
            "id": note.id,
            "lemma": note.lemma,
            "translation_ru": note.translation_ru,
            "example_fi": note.example_fi,
            "example_ru": note.example_ru,
            "kind": note.kind.value,
            "meta": note.meta,
        }
    )


async def test_after_plus_the_phrase_is_in_deck(client, book):
    _, chapter_id, _ = book
    await post(client, "/api/phrase/cards", address(chapter_id))
    r = await post(client, "/api/phrase", address(chapter_id))
    assert (await r.json())["in_deck"] is True
    other = await post(client, "/api/phrase", address(chapter_id, ON_KAUKANA))
    assert (await other.json())["in_deck"] is False


async def test_a_second_plus_is_a_duplicate(client, book, fake, session_factory):
    _, chapter_id, _ = book
    await post(client, "/api/phrase/cards", address(chapter_id))

    r = await post(client, "/api/phrase/cards", address(chapter_id))

    assert await r.json() == {"status": "duplicate", "deck": "Kirja - гл.1"}
    assert len(await all_notes(session_factory)) == 1
    assert len(fake.requests) == 1


async def test_double_plus_makes_one_note(session_factory, book, tmp_path):
    _, chapter_id, _ = book
    fake = FakeOpenAI(delay=0.2)
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path))) as client:
        first, second = await asyncio.gather(
            post(client, "/api/phrase/cards", address(chapter_id)),
            post(client, "/api/phrase/cards", address(chapter_id)),
        )
        statuses = sorted([(await first.json())["status"], (await second.json())["status"]])
    assert statuses == ["duplicate", "saved"]
    assert len(await all_notes(session_factory)) == 1
    assert len(fake.requests) == 1


async def test_plus_uses_the_cached_phrase(client, book, fake):
    _, chapter_id, _ = book
    await post(client, "/api/phrase", address(chapter_id))
    await post(client, "/api/phrase/cards", address(chapter_id))
    assert len(fake.requests) == 1


async def test_a_phrase_and_a_word_share_the_chapter_deck(client, book, session_factory):
    _, chapter_id, _ = book
    await post(client, "/api/phrase/cards", address(chapter_id))
    await post(client, "/api/phrase/cards", address(chapter_id, ON_KAUKANA))
    notes = await all_notes(session_factory)
    assert len(notes) == 2
    assert len({n.deck_id for n in notes}) == 1


async def test_a_pattern_gets_no_inflection_cards(client, book, session_factory):
    _, chapter_id, _ = book
    await post(client, "/api/phrase/cards", address(chapter_id))
    now = datetime.now(UTC)
    async with session_factory() as session:
        await sync_user_card_types(session, OWNER, now)
        await session.commit()
        cards = (await session.scalars(select(Card))).all()
        # Recognition and, since 8.3, production right away; no inflection.
        assert sorted(c.type for c in cards) == sorted([CardType.recognition, CardType.production])
        # Even a pattern with verified forms (never made so, but a guard):
        # no forms to quiz.
        note = (await session.scalars(select(Note))).one()
        note.meta = {
            **note.meta,
            "forms_verified": True,
            "principal_forms": {"preesens_1s": "olen", "nominatiivi": "talo"},
        }
        await session.flush()
        assert await ensure_card_types(session, note, now) == []


# --- card_view ---------------------------------------------------------------------


async def test_card_view_gives_kind_and_phrase_span(client, book, session_factory):
    _, chapter_id, _ = book
    await post(client, "/api/phrase/cards", address(chapter_id))
    async with session_factory() as session:
        await sync_user_card_types(session, OWNER, datetime.now(UTC))
        await session.commit()
        card = (await session.scalars(select(Card).where(Card.type == CardType.recognition))).one()
        note = await session.get(Note, card.note_id)

    body = card_view(card, note).as_json()

    assert body["kind"] == "pattern"
    assert body["phrase_span"] == [5, 16]
    assert body["lemma"] == "olla talossa"
    assert "cue" not in body


@pytest.mark.parametrize(
    "span", [None, [5], [16, 5], [0, 999], ["5", "16"], [True, 16], "5-16", [-1, 3]]
)
def test_card_view_drops_an_unusable_phrase_span(span):
    meta = {} if span is None else {"phrase_span": span}
    note = Note(
        id="n",
        lemma="olla talossa",
        translation_ru="быть в доме",
        example_fi="– Mä oon talossa, hän sanoi.",
        example_ru="—",
        kind=NoteKind.pattern,
        meta=meta,
    )
    card = Card(id="c", note_id="n", type=CardType.recognition)
    body = card_view(card, note).as_json()
    assert body["kind"] == "pattern"
    assert body["phrase_span"] is None


def test_card_view_of_a_word_has_no_phrase_span():
    note = Note(
        id="n",
        lemma="talo",
        pos="substantiivi",
        translation_ru="дом",
        example_fi="talossa",
        example_ru="в доме",
        kind=NoteKind.word,
        meta={"phrase_span": [0, 3]},
    )
    body = card_view(Card(id="c", note_id="n", type=CardType.production), note).as_json()
    assert body["kind"] == "word"
    assert body["phrase_span"] is None


# --- /api/phrase/tts ---------------------------------------------------------------


async def test_tts_speaks_the_dictionary_form(client, book, fake, tts):
    _, chapter_id, _ = book

    r = await post(client, "/api/phrase/tts", address(chapter_id))

    assert r.status == 200
    assert r.content_type == "audio/wav"
    with wave.open(BytesIO(await r.read())) as file:
        assert file.getnframes() > 0
    (call,) = tts.calls
    assert call["input"] == "olla talossa"
    # The phrase was asked once, and is cached for the popup too.
    assert len(fake.requests) == 1
    await post(client, "/api/phrase", address(chapter_id))
    assert len(fake.requests) == 1


async def test_tts_comes_from_its_cache_the_second_time(client, book, fake, tts):
    _, chapter_id, _ = book
    await post(client, "/api/phrase", address(chapter_id))
    first = await (await post(client, "/api/phrase/tts", address(chapter_id))).read()
    second = await (await post(client, "/api/phrase/tts", address(chapter_id))).read()
    assert first == second
    assert len(tts.calls) == 1
    assert len(fake.requests) == 1


async def test_tts_error_is_502(session_factory, book, tmp_path, fake):
    _, chapter_id, _ = book
    tts = FakeTTS(error=openai.APIConnectionError(request=SimpleNamespace()))
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path, tts))) as client:
        r = await post(client, "/api/phrase/tts", address(chapter_id))
        assert r.status == 502
        assert await r.json() == {"reason": "openai"}


# --- logs --------------------------------------------------------------------------


async def test_logs_never_carry_book_text(session_factory, book, tmp_path, debug_logs):
    _, chapter_id, _ = book
    fake = FakeOpenAI()
    app = build_app(session_factory, fake, tmp_path, FakeTTS())
    async with TestClient(TestServer(app)) as client:
        for where in (OON_TALOSSA, EI_NAHNYT, ON_KAUKANA):
            assert (await post(client, "/api/phrase", address(chapter_id, where))).status == 200
            assert (await post(client, "/api/phrase/cards", address(chapter_id, where))).ok
        assert (await post(client, "/api/phrase/cards", address(chapter_id))).ok  # duplicate
        assert (await post(client, "/api/phrase/tts", address(chapter_id))).status == 200
    # An OpenAI error whose message quotes the request.
    fake = FakeOpenAI(error=api_error("Invalid input: 'oon talossa' in 'Mä oon talossa'"))
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path))) as client:
        where = {"paragraph": 1, "start": 0, "end": 1}
        assert (await post(client, "/api/phrase", address(chapter_id, where))).status == 502

    text = debug_logs.text
    assert "event=reader.phrase " in text
    assert "event=reader.phrase_card " in text
    for piece in TEXT_PIECES:
        assert piece not in text, piece


async def test_phrase_log_lines_have_ids_cache_and_tokens(client, book, debug_logs):
    _, chapter_id, _ = book
    await post(client, "/api/phrase", address(chapter_id, EI_NAHNYT))
    await post(client, "/api/phrase", address(chapter_id, EI_NAHNYT))
    await post(client, "/api/phrase/cards", address(chapter_id, EI_NAHNYT))

    lines = [
        log_fields(r.getMessage())
        for r in debug_logs.records
        if r.getMessage().startswith(("event=reader.phrase ", "event=reader.phrase_card "))
    ]
    first, second, card_phrase, card = lines
    assert first["event"] == "reader.phrase"
    assert (first["chapter_id"], first["paragraph"], first["start"], first["end"]) == (
        chapter_id,
        "1",
        "1",
        "3",
    )
    assert first["words"] == "3"
    assert (first["cached"], first["input_tokens"], first["output_tokens"]) == (
        "False",
        "250",
        "30",
    )
    assert first["unknown_words"] == "1"
    assert (second["cached"], second["input_tokens"]) == ("True", "0")
    assert card_phrase["cached"] == "True"
    assert card["event"] == "reader.phrase_card"
    assert (card["status"], card["input_tokens"]) == ("saved", "0")
