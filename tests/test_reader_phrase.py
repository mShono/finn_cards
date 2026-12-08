"""POST /api/phrase, /api/phrase/cards and /api/phrase/tts (plan
2026-11-20-kirjakaveri-reader, "П9", "П10"): a phrase of 2-5 words
explained, broken down by word, saved as a kind="pattern" card and spoken,
through a real aiohttp test server. The FST is real; OpenAI is a fake. The
book is test_reader_lookup's made-up one. finish() and the schema on their
own - tests/test_phrase_finish.py; the refusals shared with the word
endpoints (401/404/409/502/503) - tests/test_reader.py."""

# The database fixtures come from test_reader_lookup; tests naming them as
# parameters "redefine" the imports for ruff.
# ruff: noqa: F811

import asyncio
import json
import wave
from datetime import UTC, datetime
from io import BytesIO

import pytest
from aiohttp.test_utils import TestClient, TestServer
from conftest import log_fields
from reader_helpers import FakeOpenAI, build_app, holders, until
from sqlalchemy import func, select
from test_phrase_finish import PARTICIPLES, PARTICIPLES_RU, answer, word
from test_reader import OWNER, header
from test_reader_lookup import (  # noqa: F401 - fixtures among them
    api_error,
    book,
    debug_logs,
    make_book,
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
from kielikaveri.reader.app import CARD_LOCKS, PHRASE_LOCKS
from kielikaveri.reader.lookup import MARK_CLOSE, MARK_OPEN
from kielikaveri.reader.phrase import (
    PHRASE_SCHEMA,
    PHRASE_SCHEMA_NAME,
    phrase_key,
    resolve_phrase,
)
from kielikaveri.srs.graduation import sync_user_card_types

# test_reader_lookup.FI[0]: "– Mä oon talossa, hän sanoi. Pavlivka on kaukana."
# words: Mä0 oon1 talossa2 hän3 sanoi4 | Pavlivka5 on6 kaukana7
# FI[1]: "Kukaan ei nähnyt häntä." - Kukaan0 ei1 nähnyt2 häntä3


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


def phrase_openai(*, error: Exception | None = None, text=None, answers=None) -> FakeOpenAI:
    """The phrase call only, answered by the phrase it is sent; any other
    call is a test failure here (a pattern needs no lemma, forms or excerpt)."""
    answers = ANSWERS if answers is None else answers
    return FakeOpenAI(
        {PHRASE_SCHEMA_NAME: lambda p: answers[p["phrase"]]},
        error=error,
        text=text,
        usage=(250, 30),
    )


@pytest.fixture
def fake():
    return phrase_openai()


@pytest.fixture
def tts():
    return FakeTTS()


@pytest.fixture
async def client(session_factory, fake, tmp_path, tts):
    app = build_app(session_factory, tmp_path, client=fake, tts=tts)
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
    fake = phrase_openai(answers=answers)
    async with TestClient(TestServer(build_app(session_factory, tmp_path, client=fake))) as client:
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
    fake = phrase_openai(text=json.dumps(idiom))
    async with TestClient(TestServer(build_app(session_factory, tmp_path, client=fake))) as client:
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
    fake = phrase_openai()
    gate = fake.hold()
    app = build_app(session_factory, tmp_path, client=fake)
    async with TestClient(TestServer(app)) as client:
        taps = [
            asyncio.create_task(post(client, "/api/phrase", address(chapter_id))) for _ in range(2)
        ]
        # One request is at the model, the other waits for the phrase's lock.
        await until(lambda: len(fake.requests) == 2 or holders(app[PHRASE_LOCKS]) == 2)
        gate.set()
        first, second = await asyncio.gather(*taps)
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
        '{"chapter_id": 5, "paragraph": 0, "start": 1, "end": 2}',
        '{"chapter_id": "c", "paragraph": 0, "start": "1", "end": 2}',
        # A word's body: no range.
        '{"chapter_id": "c", "paragraph": 0, "token": 1}',
    ],
)
async def test_bad_body_is_400(client, book, fake, payload):
    for path in ("/api/phrase", "/api/phrase/cards", "/api/phrase/tts"):
        r = await client.post(path, data=payload, headers=header())
        assert r.status == 400, path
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
async def test_unusable_answer_is_502_and_not_cached(client, book, fake, session_factory, text):
    _, chapter_id, _ = book
    fake.text = text

    r = await post(client, "/api/phrase", address(chapter_id))

    assert (r.status, await r.json()) == (502, {"reason": "openai"})
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(LookupCache)) == 0


# --- finish() through the API (finish() itself - tests/test_phrase_finish.py) -----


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
    fake = phrase_openai(answers=answers)
    async with TestClient(TestServer(build_app(session_factory, tmp_path, client=fake))) as client:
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


async def test_five_words_are_fine_and_six_are_400(session_factory, book, tmp_path):
    _, chapter_id, _ = book
    async with session_factory() as session:
        chapter = await session.get(BookChapter, chapter_id)
        chapter.fi_paragraphs = [*chapter.fi_paragraphs, PARTICIPLES]
        chapter.source_paragraphs = [*chapter.source_paragraphs, PARTICIPLES_RU]
        await session.commit()
    five = {"paragraph": 3, "start": 4, "end": 8}
    answers = {"Juokseva poika huusi istuvalle naiselle": answer(translation_ru="x")}
    fake = phrase_openai(answers=answers)
    async with TestClient(TestServer(build_app(session_factory, tmp_path, client=fake))) as client:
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


# --- /api/phrase/cards -------------------------------------------------------------


async def test_plus_saves_a_pattern_note_to_the_chapter_deck(client, book, fake, session_factory):
    _, chapter_id, _ = book
    await post(client, "/api/phrase", address(chapter_id))  # the popup first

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
    # Only the popup's phrase call, from the cache: a pattern settles no
    # lemma and no forms.
    assert len(fake.requests) == 1
    # The note is a valid card, as /add's are.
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
    fake = phrase_openai()
    gate = fake.hold()
    app = build_app(session_factory, tmp_path, client=fake)
    async with TestClient(TestServer(app)) as client:
        taps = [
            asyncio.create_task(post(client, "/api/phrase/cards", address(chapter_id)))
            for _ in range(2)
        ]
        # One ➕ is at the model, the other waits for the phrase's card lock.
        await until(lambda: holders(app[CARD_LOCKS]) == 2)
        gate.set()
        first, second = await asyncio.gather(*taps)
        statuses = sorted([(await first.json())["status"], (await second.json())["status"]])
    assert statuses == ["duplicate", "saved"]
    assert len(await all_notes(session_factory)) == 1
    assert len(fake.requests) == 1


# --- the saved phrase on its card and its screen ----------------------------------


async def test_a_saved_idiom_shows_its_breakdown_on_the_card_and_the_note_screen(
    client, book, session_factory
):
    """What /api/phrase/cards stores is what card_view and /api/notes/{id}
    read (card_view on its own - tests/test_learn_core.py)."""
    _, chapter_id, _ = book
    await post(client, "/api/phrase/cards", address(chapter_id, ON_KAUKANA))
    async with session_factory() as session:
        await sync_user_card_types(session, OWNER, datetime.now(UTC))
        await session.commit()
        card = (await session.scalars(select(Card).where(Card.type == CardType.recognition))).one()
        note = await session.get(Note, card.note_id)
    words = [word("on", "olla", "3 л. ед. ч."), word("kaukana", "kaukana", "наречие")]

    body = card_view(card, note).as_json()
    screen = await (await client.get(f"/api/notes/{note.id}", headers=header())).json()

    assert (body["kind"], body["lemma"]) == ("pattern", "olla kaukana")
    start, end = body["phrase_span"]
    assert note.example_fi[start:end] == "on kaukana"
    assert "cue" not in body
    for shown in (body, screen):
        assert shown["words"] == words
        assert (shown["note_ru"], shown["is_idiom"]) == ("Это о расстоянии.", True)
    assert screen["kind"] == "pattern"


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
    # The clip comes from its own cache the second time.
    again = await post(client, "/api/phrase/tts", address(chapter_id))
    assert await again.read() == await r.read()
    assert len(tts.calls) == 1


# --- logs --------------------------------------------------------------------------


async def test_logs_never_carry_book_text(session_factory, book, tmp_path, debug_logs):
    _, chapter_id, _ = book
    fake = phrase_openai()
    app = build_app(session_factory, tmp_path, client=fake, tts=FakeTTS())
    async with TestClient(TestServer(app)) as client:
        for where in (OON_TALOSSA, EI_NAHNYT, ON_KAUKANA):
            assert (await post(client, "/api/phrase", address(chapter_id, where))).status == 200
            assert (await post(client, "/api/phrase/cards", address(chapter_id, where))).ok
        assert (await post(client, "/api/phrase/cards", address(chapter_id))).ok  # duplicate
        assert (await post(client, "/api/phrase/tts", address(chapter_id))).status == 200
    # An OpenAI error whose message quotes the request.
    fake = phrase_openai(error=api_error("Invalid input: 'oon talossa' in 'Mä oon talossa'"))
    async with TestClient(TestServer(build_app(session_factory, tmp_path, client=fake))) as client:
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
    await post(client, "/api/phrase", address(chapter_id, ON_KAUKANA))

    lines = [
        log_fields(r.getMessage())
        for r in debug_logs.records
        if r.getMessage().startswith(("event=reader.phrase ", "event=reader.phrase_card "))
    ]
    first, second, card_phrase, card, idiom = lines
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
    # A breakdown, a note and a suggestion there: counted as such.
    assert (idiom["words"], idiom["breakdown"], idiom["no_lemma"]) == ("2", "2", "0")
    assert (idiom["note"], idiom["suggestion"]) == ("yes", "yes")
