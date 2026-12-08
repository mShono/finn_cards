"""POST /api/phrase, /api/phrase/cards and /api/phrase/tts (plan
2026-11-20-kirjakaveri-reader, "П9", "П10"): a phrase of 2-5 words
explained, broken down by word, saved as a kind="pattern" card and spoken,
through a real aiohttp test server. The FST is real; OpenAI is a fake. The
book is test_reader_lookup's made-up one; the participles' paragraphs are
made up here (finish() on its own)."""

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

from kielikaveri.db.models import (
    BookChapter,
    Card,
    CardType,
    Deck,
    LookupCache,
    Note,
    NoteKind,
)
from kielikaveri.import_cards import load_validator
from kielikaveri.learn_core import card_view
from kielikaveri.reader import phrase as phrase_module
from kielikaveri.reader.app import LOOKUP_CLIENT, TTS_CLIENT, make_app
from kielikaveri.reader.lookup import MARK_CLOSE, MARK_OPEN
from kielikaveri.reader.phrase import (
    PHRASE_INSTRUCTIONS,
    PHRASE_SCHEMA,
    PHRASE_SCHEMA_NAME,
    finish,
    marked_lemmas,
    phrase_key,
    resolve_phrase,
)
from kielikaveri.srs.graduation import ensure_card_types, sync_user_card_types

# test_reader_lookup.FI[0]: "– Mä oon talossa, hän sanoi. Pavlivka on kaukana."
# words: Mä0 oon1 talossa2 hän3 sanoi4 | Pavlivka5 on6 kaukana7
# FI[1]: "Kukaan ei nähnyt häntä." - Kukaan0 ei1 nähnyt2 häntä3


def word(surface, lemma, form_ru="", translation_ru="", is_proper=None):
    """A breakdown entry; with is_proper, the model's (v3) entry."""
    entry = {
        "surface": surface,
        "lemma": lemma,
        "form_ru": form_ru,
        "translation_ru": translation_ru,
    }
    return entry if is_proper is None else entry | {"is_proper": is_proper}


def answer(**fields) -> dict:
    """A v2 model answer: an empty breakdown, no note, no suggestion,
    unless given."""
    return {
        "is_idiom": False,
        "phrase_fi": "",
        "translation_ru": "",
        "words": [],
        "note_ru": "",
        "suggestion": None,
        "source_sentences": [0],
    } | fields


OON_TALOSSA_WORDS = [
    word("oon", "olla", "1 л. ед. ч., разг.", "есть"),
    word("talossa", "talo", "инессив ед. ч.", "в доме"),
]
ANSWERS = {
    # A free combination: the model's "olla talossa" is never shown.
    "oon talossa": answer(
        phrase_fi="olla talossa",
        translation_ru="в доме",
        words=OON_TALOSSA_WORDS,
        # Sentence words: Mä0 oon1 talossa2 hän3 sanoi4.
        suggestion={"start": 0, "end": 2, "phrase_ru": "я в доме"},
    ),
    "on kaukana": answer(
        is_idiom=True,
        phrase_fi="olla  kaukana ",
        translation_ru="быть далеко",
        words=[word("on", "olla", "3 л. ед. ч."), word("kaukana", "kaukana", "наречие")],
        note_ru=" Это\n о расстоянии. ",
        # Sentence words: Pavlivka0 on1 kaukana2 - the paragraph's 5..7.
        suggestion={"start": 0, "end": 2, "phrase_ru": " Павловка  далеко "},
        source_sentences=[1],
    ),
    # A made-up form in an idiom (the FST knows no "riensiä"): flagged, not
    # refused.
    "ei nähnyt häntä": answer(
        is_idiom=True,
        phrase_fi="ei nähdä riensiä",
        translation_ru="не видеть его",
        words=[word("ei", "ei"), word("nähnyt", "nähdä"), word("häntä", "hän")],
        source_sentences=[7],
    ),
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
    "Павловка",
    "расстоянии",
    "инессив",
    "Pavlivka",
    "я в доме",
    "Mä oon",
    "1 л. ед. ч.",
    "наречие",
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

    def __init__(self, delay: float = 0.0, error: Exception | None = None, text=None, answers=None):
        self.answers = ANSWERS if answers is None else answers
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
        return _response(self.answers[json.loads(kwargs["input"])["phrase"]])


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
        # A free combination: the chapter's text, not the model's string.
        "phrase_fi": "oon talossa",
        "surface": "oon talossa",
        "translation_ru": "в доме",
        "is_idiom": False,
        "sentence_ru": "— Я в доме, — сказал он.",
        "unknown_words": [],
        "in_deck": False,
        "words": OON_TALOSSA_WORDS,
        "note_ru": "",
        "suggestion": {"start": 0, "end": 2, "surface": "Mä oon talossa", "phrase_ru": "я в доме"},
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
        "sentence_words": [
            {"n": 0, "fi": "Mä"},
            {"n": 1, "fi": "oon"},
            {"n": 2, "fi": "talossa"},
            {"n": 3, "fi": "hän"},
            {"n": 4, "fi": "sanoi"},
        ],
        "marked": {"start": 1, "end": 2},
        # 10.9: the FST's lemmas of each marked word, to pick from.
        "marked_words": [
            {"fi": "oon", "fst_lemmas": ["olla"]},
            {"fi": "talossa", "fst_lemmas": ["talo"]},
        ],
        "original_sentences": [
            {"n": 0, "ru": "— Я в доме, — сказал он."},
            {"n": 1, "ru": "Павловка далеко."},
        ],
    }


def test_the_schema_is_strict_and_asks_is_idiom_first():
    assert PHRASE_SCHEMA["required"][0] == "is_idiom"
    assert set(PHRASE_SCHEMA["required"]) == set(PHRASE_SCHEMA["properties"])
    assert PHRASE_SCHEMA["additionalProperties"] is False
    word_schema = PHRASE_SCHEMA["properties"]["words"]["items"]
    assert word_schema["required"] == [
        "surface",
        "lemma",
        "form_ru",
        "translation_ru",
        "is_proper",
    ]
    assert word_schema["properties"]["is_proper"] == {"type": "boolean"}
    assert "fst_lemmas" in PHRASE_INSTRUCTIONS
    assert "is_proper" in PHRASE_INSTRUCTIONS
    suggestion = PHRASE_SCHEMA["properties"]["suggestion"]["anyOf"]
    assert {"type": "null"} in suggestion
    (obj,) = [s for s in suggestion if s.get("type") == "object"]
    assert obj["additionalProperties"] is False
    assert set(obj["required"]) == set(obj["properties"]) == {"start", "end", "phrase_ru"}


async def test_the_model_numbers_the_words_of_the_second_sentence_from_zero(client, book, fake):
    _, chapter_id, _ = book

    await post(client, "/api/phrase", address(chapter_id, ON_KAUKANA))

    sent = json.loads(fake.requests[0]["input"])
    assert sent["sentence_words"] == [
        {"n": 0, "fi": "Pavlivka"},
        {"n": 1, "fi": "on"},
        {"n": 2, "fi": "kaukana"},
    ]
    assert sent["marked"] == {"start": 1, "end": 2}


async def test_the_phrase_comes_from_the_database_not_the_client(client, book, fake):
    _, chapter_id, _ = book
    payload = {**address(chapter_id), "surface": "hakea", "phrase_fi": "hakea", "text": "x"}

    r = await post(client, "/api/phrase", payload)

    assert (await r.json())["surface"] == "oon talossa"
    assert json.loads(fake.requests[0]["input"])["phrase"] == "oon talossa"


async def test_an_idiom_keeps_the_models_dictionary_form_cleaned(client, book):
    _, chapter_id, _ = book
    r = await post(client, "/api/phrase", address(chapter_id, ON_KAUKANA))
    body = await r.json()
    assert body["phrase_fi"] == "olla kaukana"
    assert body["surface"] == "on kaukana"
    assert body["is_idiom"] is True
    assert body["sentence_ru"] == "Павловка далеко."
    assert body["note_ru"] == "Это о расстоянии."
    assert body["words"] == [
        word("on", "olla", "3 л. ед. ч."),
        word("kaukana", "kaukana", "наречие"),
    ]


async def test_suggestion_numbers_of_the_second_sentence_map_to_the_paragraph(client, book):
    _, chapter_id, _ = book
    r = await post(client, "/api/phrase", address(chapter_id, ON_KAUKANA))
    suggestion = (await r.json())["suggestion"]
    assert suggestion == {
        "start": 5,
        "end": 7,
        "surface": "Pavlivka on kaukana",
        "phrase_ru": "Павловка далеко",
    }


async def test_free_combination_is_the_chapter_text_whatever_the_model_says(
    session_factory, book, tmp_path
):
    _, chapter_id, _ = book
    answers = {
        "oon talossa": answer(
            phrase_fi="olen talo",
            translation_ru="в доме",
            words=OON_TALOSSA_WORDS,
        )
    }
    fake = FakeOpenAI(answers=answers)
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path))) as client:
        body = await (await post(client, "/api/phrase", address(chapter_id))).json()
        assert (await post(client, "/api/phrase/cards", address(chapter_id))).status == 200
    assert body["phrase_fi"] == "oon talossa"
    assert body["unknown_words"] == []
    (note,) = await all_notes(session_factory)
    assert note.lemma == "oon talossa"
    assert note.translation_ru == "в доме"


async def test_words_the_fst_does_not_know_are_flagged_not_refused(client, book):
    _, chapter_id, _ = book

    r = await post(client, "/api/phrase", address(chapter_id, EI_NAHNYT))

    assert r.status == 200
    body = await r.json()
    assert body["phrase_fi"] == "ei nähdä riensiä"
    assert body["unknown_words"] == ["riensiä"]
    assert [w["lemma"] for w in body["words"]] == ["ei", "nähdä", "hän"]
    # Sentence 7 is not there: the whole original paragraph instead.
    assert body["sentence_ru"] == "Никто его не видел."


async def test_a_four_word_phrase_up_to_the_sentence_end_is_fine(session_factory, book, tmp_path):
    _, chapter_id, _ = book
    idiom = answer(is_idiom=True, phrase_fi="kukaan ei nähdä jotakuta", translation_ru="x")
    fake = FakeOpenAI(text=json.dumps(idiom))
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
    # The model's answer as it came, cleaned; finish() runs on each request.
    assert rows[0].result["phrase_fi"] == "olla talossa"
    # is_proper is kept (False when the model left it out), never shown.
    assert rows[0].result["words"] == [w | {"is_proper": False} for w in OON_TALOSSA_WORDS]
    assert rows[0].result["suggestion"] == {"start": 0, "end": 2, "phrase_ru": "я в доме"}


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
        (0, 5),  # six words (and two sentences)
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
        # The v1 answer: no breakdown, note or suggestion.
        '{"phrase_fi": "olla", "is_idiom": false, "translation_ru": "x", "source_sentences": []}',
        json.dumps(answer(is_idiom=True, phrase_fi=" ", translation_ru="x")),
        json.dumps(answer(translation_ru="  ")),
        json.dumps(answer(is_idiom="no", phrase_fi="olla", translation_ru="x")),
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


# --- finish(): the server's check of the answer (П10) -----------------------------

# Made-up paragraphs; the second sentence of PARTICIPLES starts at word 4:
# Hän0 tunsi1 itsensä2 väsyneeksi3 | Juokseva4 poika5 huusi6 istuvalle7
# naiselle8 ja9 nukkuvat10 lapset11 heräsivät12
PARTICIPLES = (
    "Hän tunsi itsensä väsyneeksi. Juokseva poika huusi istuvalle naiselle, "
    "ja nukkuvat lapset heräsivät."
)
PARTICIPLES_RU = "Он чувствовал усталость. Бегущий мальчик крикнул, и дети проснулись."
# Tunsin0 hänen1 kiihottuneen2 kyselyistään3 hänen4 päässään5
# vilahtelevista6 kuvista7
VILAHTELEVISTA = "Tunsin hänen kiihottuneen kyselyistään, hänen päässään vilahtelevista kuvista."
VILAHTELEVISTA_RU = "Я чувствовал, что он возбуждён от мелькающих у него в голове картинок."


def target_of(text, source, start, end):
    chapter = SimpleNamespace(id="c", fi_paragraphs=[text], source_paragraphs=[source])
    return resolve_phrase(chapter, 0, start, end)


def cached(**fields) -> dict:
    """What the cache keeps for a phrase: the cleaned model answer."""
    result = answer(**fields)
    del result["source_sentences"]
    return result | {"sentence_ru": "—"}


def test_resolve_phrase_numbers_the_sentence_words():
    target = target_of(PARTICIPLES, PARTICIPLES_RU, 7, 8)
    assert target.words == ("istuvalle", "naiselle")
    assert target.sentence_first == 4
    assert target.sentence_words[:3] == ("Juokseva", "poika", "huusi")


def test_a_participle_lemma_is_the_verb():
    # vilahtelevista: the FST has only the participle reading of
    # vilahdella; the model's "vilahteleva" is not a lemma of it.
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 6, 7)
    shown = finish(
        target,
        cached(
            translation_ru="от мелькающих картинок",
            words=[
                word("vilahtelevista", "vilahteleva", "причастие", "мелькающих"),
                word("kuvista", "kuva", "элатив мн. ч.", "картинок"),
            ],
        ),
    )
    assert shown["phrase_fi"] == "vilahtelevista kuvista"
    assert [w["lemma"] for w in shown["words"]] == ["vilahdella", "kuva"]
    assert shown["words"][0]["form_ru"] == "причастие"
    assert shown["unknown_words"] == []


@pytest.mark.parametrize(
    ("start", "model_lemmas", "lemmas"),
    [
        # juokseva: juosta+V+Act+PrsPrc and juokseva+A - the model's
        # adjective is brought to the verb.
        (4, ["juokseva", "poika"], ["juosta", "poika"]),
        # A lemma the FST does not give: the verb wins over its adjective
        # twin and the place name "Juokseva".
        (4, ["juoksija", "poika"], ["juosta", "poika"]),
        # The model's verb stays.
        (4, ["juosta", "poika"], ["juosta", "poika"]),
        (7, ["istuva", "nainen"], ["istua", "nainen"]),
        (10, ["nukkuva", "lapsi"], ["nukkua", "lapsi"]),
    ],
)
def test_participle_to_verb(start, model_lemmas, lemmas):
    target = target_of(PARTICIPLES, PARTICIPLES_RU, start, start + 1)
    model_words = [word(s, m) for s, m in zip(target.words, model_lemmas, strict=True)]
    shown = finish(target, cached(translation_ru="x", words=model_words))
    assert [w["lemma"] for w in shown["words"]] == lemmas
    assert [w["surface"] for w in shown["words"]] == list(target.words)
    assert shown["unknown_words"] == []


def test_a_sentence_initial_capital_is_lowercased_when_the_fst_knows_the_word():
    target = target_of(PARTICIPLES, PARTICIPLES_RU, 4, 5)
    shown = finish(target, cached(translation_ru="бегущий мальчик"))
    assert target.surface == "Juokseva poika"
    assert shown["phrase_fi"] == "juokseva poika"


@pytest.mark.parametrize(
    ("text", "start", "phrase_fi"),
    [
        # Known only capitalized (a name): kept.
        ("Helsinki on kaukana.", 0, "Helsinki on"),
        # Unknown altogether: kept, and flagged.
        ("Pavlivka on kaukana.", 0, "Pavlivka on"),
        # Not the sentence's first word: as in the text.
        ("Hän näki Maija Virtasen.", 2, "Maija Virtasen"),
    ],
)
def test_a_capital_stays_otherwise(text, start, phrase_fi):
    target = target_of(text, "Текст.", start, start + 1)
    shown = finish(target, cached(translation_ru="x"))
    assert shown["phrase_fi"] == phrase_fi


def test_a_word_the_fst_does_not_know_keeps_its_surface_as_lemma():
    target = target_of("Pavlivka on kaukana.", "Павловка далеко.", 0, 1)
    shown = finish(
        target,
        cached(translation_ru="x", words=[word("Pavlivka", "Pavlivkaja"), word("on", "olla")]),
    )
    assert [w["lemma"] for w in shown["words"]] == ["Pavlivka", "olla"]
    # Once: the phrase's own check and the breakdown's are merged.
    assert shown["unknown_words"] == ["Pavlivka"]


def test_a_lemma_not_of_the_fst_shows_the_fsts_variants_without_a_warning():
    # kuvista: kuvi+N+Sg+Ela and kuva+N+Pl+Ela - "kuvat" is neither. The
    # FST knows the word, so no ⚠️ (10.9).
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 6, 7)
    shown = finish(
        target,
        cached(
            translation_ru="x",
            words=[word("vilahtelevista", "vilahdella"), word("kuvista", "kuvat")],
        ),
    )
    assert [w["lemma"] for w in shown["words"]] == ["vilahdella", "kuvi / kuva"]
    assert shown["unknown_words"] == []


def test_the_warning_is_only_for_a_word_the_fst_does_not_know():
    # kiihottumustaan: no reading at all - the one word flagged, whatever
    # the model's lemma; kasautunutta, with an invented lemma, is not.
    text = "Hän purki kasautunutta kiihottumustaan."
    target = target_of(text, "Он снимал накопившееся возбуждение.", 2, 3)
    shown = finish(
        target,
        cached(
            translation_ru="x",
            words=[word("kasautunutta", "kasautuma"), word("kiihottumustaan", "kiihottumus")],
        ),
    )
    assert [w["lemma"] for w in shown["words"]] == ["kasautua", "kiihottumustaan"]
    assert shown["unknown_words"] == ["kiihottumustaan"]


def test_the_model_is_shown_the_fsts_lemmas_of_each_marked_word():
    target = target_of("Kalle tuli kotiin. Kuvista puhuttiin.", "Текст.", 0, 1)
    assert marked_lemmas(target) == [["kalle", "Ka", "Kalli", "Kalle"], ["tulla", "tuli"]]
    target = target_of("Pavlivka on kaukana.", "Текст.", 0, 1)
    assert marked_lemmas(target) == [[], ["olla"]]


@pytest.mark.parametrize(
    ("text", "is_proper", "phrase_fi"),
    [
        # 10.9: a name the model marked keeps its capital - the FST alone
        # would lowercase it (kalle+N).
        ("Kalle tuli kotiin.", True, "Kalle tuli"),
        ("Turku on kaunis.", True, "Turku on"),
        # "Vanha" is a surname to the FST (+Prop) too: the model decides.
        ("Vanha mies istui.", False, "vanha mies"),
        ("Kalle tuli kotiin.", False, "kalle tuli"),
    ],
)
def test_a_name_at_the_sentence_start_keeps_its_capital(text, is_proper, phrase_fi):
    target = target_of(text, "Текст.", 0, 1)
    first, second = target.words
    model_words = [word(first, "x", is_proper=is_proper), word(second, "y", is_proper=False)]
    shown = finish(target, cached(translation_ru="x", words=model_words))
    assert shown["phrase_fi"] == phrase_fi
    # is_proper stays the server's: the breakdown shows the four fields.
    assert all(set(w) == {"surface", "lemma", "form_ru", "translation_ru"} for w in shown["words"])


async def test_is_proper_from_the_model_reaches_the_answer(
    session_factory, book, tmp_path, debug_logs
):
    _, chapter_id, _ = book
    async with session_factory() as session:
        chapter = await session.get(BookChapter, chapter_id)
        chapter.fi_paragraphs = [*chapter.fi_paragraphs, "Kalle tuli kotiin."]
        chapter.source_paragraphs = [*chapter.source_paragraphs, "Калле пришёл домой."]
        await session.commit()
    answers = {
        "Kalle tuli": answer(
            translation_ru="Калле пришёл",
            words=[
                word("Kalle", "Kalle", "имя, номинатив", "Калле", is_proper=True),
                word("tuli", "tulla", "прош. вр., 3 л. ед. ч.", "пришёл", is_proper=False),
            ],
        )
    }
    fake = FakeOpenAI(answers=answers)
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path))) as client:
        r = await post(
            client, "/api/phrase", address(chapter_id, {"paragraph": 3, "start": 0, "end": 1})
        )
        assert r.status == 200
        body = await r.json()
    assert body["phrase_fi"] == "Kalle tuli"
    assert [w["lemma"] for w in body["words"]] == ["Kalle", "tulla"]
    assert body["unknown_words"] == []
    sent = json.loads(fake.requests[0]["input"])
    assert sent["marked_words"] == [
        {"fi": "Kalle", "fst_lemmas": ["kalle", "Ka", "Kalli", "Kalle"]},
        {"fi": "tuli", "fst_lemmas": ["tulla", "tuli"]},
    ]
    # Neither the words nor the FST's lemmas reach the logs.
    for piece in ("Kalle", "kalle", "Kalli", "tulla", "Калле", "kotiin"):
        assert piece not in debug_logs.text, piece


def test_the_breakdown_follows_the_chapter_not_the_model():
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 4, 7)
    shown = finish(
        target,
        cached(
            translation_ru="x",
            # Out of order, one missing, one extra, a surface with a comma.
            words=[
                word("kuvista,", "kuva", "элатив", "картинок"),
                word("hänen", "hän", "генитив", "его"),
                word("talossa", "talo", "инессив", "в доме"),
                word("vilahtelevista", "vilahdella", "причастие", "мелькающих"),
            ],
        ),
    )
    assert shown["words"] == [
        word("hänen", "hän", "генитив", "его"),
        # Missing: the FST's lemma, when it has one only.
        word("päässään", "pää"),
        word("vilahtelevista", "vilahdella", "причастие", "мелькающих"),
        word("kuvista", "kuva", "элатив", "картинок"),
    ]
    assert shown["unknown_words"] == []


def test_a_surface_match_wins_over_the_position():
    # Marked [päässään, vilahtelevista]; the model gave [vilahtelevista, X]:
    # päässään must not take vilahtelevista's entry by position.
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 5, 6)
    shown = finish(
        target,
        cached(
            translation_ru="x",
            words=[
                word("vilahtelevista", "vilahdella", "причастие", "мелькающих"),
                word("talossa", "talo", "инессив", "в доме"),
            ],
        ),
    )
    assert shown["words"] == [
        word("päässään", "pää"),
        word("vilahtelevista", "vilahdella", "причастие", "мелькающих"),
    ]
    assert shown["unknown_words"] == []


def test_equal_lengths_fall_back_to_the_position():
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 5, 6)
    shown = finish(
        target,
        cached(
            translation_ru="x",
            words=[word("paassaan", "pää", "инессив"), word("vilahtelevista", "vilahdella")],
        ),
    )
    assert shown["words"][0] == word("päässään", "pää", "инессив")


def test_a_breakdown_the_model_skipped_comes_from_the_fst():
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 5, 7)
    shown = finish(target, cached(translation_ru="x", words=[]))
    # kuvista has two lemmas: none is guessed, both shown, nothing flagged.
    assert [w["lemma"] for w in shown["words"]] == ["pää", "vilahdella", "kuvi / kuva"]
    assert all(w["form_ru"] == w["translation_ru"] == "" for w in shown["words"])
    assert shown["unknown_words"] == []


def test_a_suggestion_maps_sentence_numbers_to_the_paragraph():
    # The second sentence: its words 0..2 are the paragraph's 4..6.
    target = target_of(PARTICIPLES, PARTICIPLES_RU, 5, 6)
    suggestion = {"start": 0, "end": 2, "phrase_ru": "бегущий мальчик кричал"}
    shown = finish(target, cached(translation_ru="x", suggestion=suggestion))
    assert shown["suggestion"] == {
        "start": 4,
        "end": 6,
        "surface": "Juokseva poika huusi",
        "phrase_ru": "бегущий мальчик кричал",
    }


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (0, 1),  # Juokseva poika: none of the selection
        (0, 3),  # up to istuvalle: naiselle left out
        (4, 6),  # naiselle, ja, nukkuvat: istuvalle left out
    ],
)
def test_a_suggestion_without_the_whole_selection_is_dropped(start, end):
    # The selection: istuvalle naiselle, the sentence's 3..4 (10.9).
    target = target_of(PARTICIPLES, PARTICIPLES_RU, 7, 8)
    suggestion = {"start": start, "end": end, "phrase_ru": "x"}
    shown = finish(target, cached(translation_ru="x", suggestion=suggestion))
    assert shown["suggestion"] is None


def test_a_wider_suggestion_in_the_first_sentence():
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 6, 7)
    suggestion = {"start": 4, "end": 7, "phrase_ru": "мелькающие в голове картинки"}
    shown = finish(target, cached(translation_ru="x", suggestion=suggestion))
    assert shown["suggestion"] == {
        "start": 4,
        "end": 7,
        "surface": "hänen päässään vilahtelevista kuvista",
        "phrase_ru": "мелькающие в голове картинки",
    }


@pytest.mark.parametrize(
    "suggestion",
    [
        None,
        {"start": 0, "end": 9, "phrase_ru": "x"},  # past the sentence (its 9 words)
        {"start": -1, "end": 1, "phrase_ru": "x"},  # into the first sentence
        {"start": 2, "end": 8, "phrase_ru": "x"},  # 7 words
        {"start": 2, "end": 7, "phrase_ru": "x"},  # 6 words
        {"start": 2, "end": 2, "phrase_ru": "x"},  # one word
        {"start": 3, "end": 2, "phrase_ru": "x"},  # backwards
        {"start": 3, "end": 4, "phrase_ru": "x"},  # the selection itself (7..8)
        {"start": 3, "end": 4.0, "phrase_ru": "x"},
        {"start": True, "end": 1, "phrase_ru": "x"},
        {"start": "0", "end": 1, "phrase_ru": "x"},
        {"start": 0, "end": 1, "phrase_ru": "  "},
        {"start": 0, "end": 1},
        "0-1",
    ],
)
def test_an_unusable_suggestion_is_dropped(suggestion):
    target = target_of(PARTICIPLES, PARTICIPLES_RU, 7, 8)
    shown = finish(target, cached(translation_ru="x", suggestion=suggestion))
    assert shown["suggestion"] is None


def test_five_words_are_the_most_a_suggestion_takes():
    target = target_of(PARTICIPLES, PARTICIPLES_RU, 7, 8)
    suggestion = {"start": 2, "end": 6, "phrase_ru": "x"}
    shown = finish(target, cached(translation_ru="x", suggestion=suggestion))
    assert (shown["suggestion"]["start"], shown["suggestion"]["end"]) == (6, 10)


async def test_five_words_are_fine_and_six_are_400(session_factory, book, tmp_path):
    _, chapter_id, _ = book
    async with session_factory() as session:
        chapter = await session.get(BookChapter, chapter_id)
        chapter.fi_paragraphs = [*chapter.fi_paragraphs, PARTICIPLES]
        chapter.source_paragraphs = [*chapter.source_paragraphs, PARTICIPLES_RU]
        await session.commit()
    five = {"paragraph": 3, "start": 4, "end": 8}
    answers = {"Juokseva poika huusi istuvalle naiselle": answer(translation_ru="x")}
    fake = FakeOpenAI(answers=answers)
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path))) as client:
        r = await post(client, "/api/phrase", address(chapter_id, five))
        assert r.status == 200
        body = await r.json()
        assert len(body["words"]) == 5
        assert body["phrase_fi"] == "juokseva poika huusi istuvalle naiselle"
        six = {"paragraph": 3, "start": 4, "end": 9}
        for path in ("/api/phrase", "/api/phrase/cards", "/api/phrase/tts"):
            r = await post(client, path, address(chapter_id, six))
            assert r.status == 400, path
            assert await r.json() == {"reason": "bad_range"}
    assert len(fake.requests) == 1


def test_a_new_schema_version_is_a_new_cache_key(monkeypatch):
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 6, 7)
    now = phrase_key("m", target)
    monkeypatch.setattr(phrase_module, "_RESULT_VERSION", "phrase-2")
    monkeypatch.setattr(phrase_module, "_FINGERPRINT", phrase_module._fingerprint())
    assert phrase_key("m", target) != now
    monkeypatch.undo()
    assert phrase_module._RESULT_VERSION == "phrase-3"
    assert phrase_key("m", target) == now


async def test_a_v2_cache_row_is_not_used(client, book, fake, session_factory, monkeypatch):
    _, chapter_id, _ = book
    async with session_factory() as session:
        chapter = await session.get(BookChapter, chapter_id)
        target = resolve_phrase(chapter, 0, 1, 2)
    with monkeypatch.context() as m:
        m.setattr(phrase_module, "_RESULT_VERSION", "phrase-2")
        m.setattr(phrase_module, "_FINGERPRINT", phrase_module._fingerprint())
        old_key = phrase_key("gpt-5.6-terra", target)
    async with session_factory() as session:
        session.add(
            LookupCache(
                key=old_key,
                chapter_id=chapter_id,
                model="gpt-5.6-terra",
                result={
                    "phrase_fi": "olla talossa",
                    "translation_ru": "быть в доме",
                    "is_idiom": False,
                    "sentence_ru": "—",
                },
            )
        )
        await session.commit()

    r = await post(client, "/api/phrase", address(chapter_id))

    assert r.status == 200
    assert (await r.json())["words"] == OON_TALOSSA_WORDS
    assert len(fake.requests) == 1


async def test_the_note_screen_gives_the_breakdown(client, book, session_factory):
    _, chapter_id, _ = book
    await post(client, "/api/phrase/cards", address(chapter_id, ON_KAUKANA))
    (note,) = await all_notes(session_factory)

    r = await client.get(f"/api/notes/{note.id}", headers=header())

    assert r.status == 200
    body = await r.json()
    assert body["kind"] == "pattern"
    assert body["is_idiom"] is True
    assert body["note_ru"] == "Это о расстоянии."
    assert body["words"] == [
        word("on", "olla", "3 л. ед. ч."),
        word("kaukana", "kaukana", "наречие"),
    ]


# --- /api/phrase/cards -------------------------------------------------------------


async def test_plus_saves_a_pattern_note_to_the_chapter_deck(client, book, fake, session_factory):
    _, chapter_id, _ = book

    r = await post(client, "/api/phrase/cards", address(chapter_id))

    assert r.status == 200
    assert await r.json() == {"status": "saved", "deck": "Kirja - гл.1"}
    (note,) = await all_notes(session_factory)
    assert note.kind == NoteKind.pattern
    assert note.lemma == "oon talossa"
    assert note.pos is None
    assert note.translation_ru == "в доме"
    assert note.example_fi == "– Mä oon talossa, hän sanoi."
    assert note.example_ru == "— Я в доме, — сказал он."
    assert note.meta == {
        "surface": "oon talossa",
        "phrase_span": [5, 16],
        "is_idiom": False,
        "words": OON_TALOSSA_WORDS,
        "note_ru": "",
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
    assert body["lemma"] == "oon talossa"
    assert body["words"] == OON_TALOSSA_WORDS
    assert body["note_ru"] == ""
    assert body["is_idiom"] is False
    assert "cue" not in body


async def test_an_idioms_note_keeps_its_breakdown_and_note(client, book, session_factory):
    _, chapter_id, _ = book
    await post(client, "/api/phrase/cards", address(chapter_id, ON_KAUKANA))
    (note,) = await all_notes(session_factory)
    assert note.lemma == "olla kaukana"
    assert note.meta["is_idiom"] is True
    assert note.meta["note_ru"] == "Это о расстоянии."
    assert [w["lemma"] for w in note.meta["words"]] == ["olla", "kaukana"]
    body = card_view(Card(id="c", note_id=note.id, type=CardType.recognition), note).as_json()
    assert body["note_ru"] == "Это о расстоянии."
    assert body["is_idiom"] is True
    assert len(body["words"]) == 2


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        (None, []),
        ("x", []),
        ([{"surface": "a"}], []),
        ([{"surface": "a", "lemma": "b", "form_ru": "c", "translation_ru": 5}], []),
        (
            [{"surface": "a", "lemma": "", "form_ru": "c", "translation_ru": "d", "x": 1}, 7],
            [{"surface": "a", "lemma": "", "form_ru": "c", "translation_ru": "d"}],
        ),
    ],
)
def test_card_view_checks_the_breakdown(words, expected):
    meta = {"origin": "reader_phrase", "note_ru": 5, "is_idiom": "yes"}
    if words is not None:
        meta["words"] = words
    note = Note(
        id="n",
        lemma="oon talossa",
        translation_ru="в доме",
        example_fi="– Mä oon talossa, hän sanoi.",
        example_ru="—",
        kind=NoteKind.pattern,
        meta=meta,
    )
    body = card_view(Card(id="c", note_id="n", type=CardType.recognition), note).as_json()
    assert body["words"] == expected
    assert body["note_ru"] == ""
    assert body["is_idiom"] is None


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
    assert body["words"] == []
    assert body["note_ru"] == ""
    assert body["is_idiom"] is None


# --- /api/phrase/tts ---------------------------------------------------------------


async def test_tts_speaks_phrase_fi(client, book, fake, tts):
    _, chapter_id, _ = book

    r = await post(client, "/api/phrase/tts", address(chapter_id))

    assert r.status == 200
    assert r.content_type == "audio/wav"
    with wave.open(BytesIO(await r.read())) as file:
        assert file.getnframes() > 0
    (call,) = tts.calls
    # A free combination: as the book has it.
    assert call["input"] == "oon talossa"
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


async def test_phrase_log_counts_the_breakdown_note_and_suggestion(client, book, debug_logs):
    _, chapter_id, _ = book
    await post(client, "/api/phrase", address(chapter_id, ON_KAUKANA))
    (line,) = [
        log_fields(r.getMessage())
        for r in debug_logs.records
        if r.getMessage().startswith("event=reader.phrase ")
    ]
    assert (line["words"], line["breakdown"], line["no_lemma"]) == ("2", "2", "0")
    assert (line["note"], line["suggestion"]) == ("yes", "yes")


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
    # The breakdown, the note and the suggestion: counted, never quoted.
    assert (first["breakdown"], first["no_lemma"]) == ("0", "0")
    assert (first["note"], first["suggestion"]) == ("no", "no")
    assert (second["cached"], second["input_tokens"]) == ("True", "0")
    assert card_phrase["cached"] == "True"
    assert card["event"] == "reader.phrase_card"
    assert (card["status"], card["input_tokens"]) == ("saved", "0")
