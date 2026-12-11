"""Photos of Finnish text, the core (plan 2026-11-20-kirjakaveri-reader,
"П11", Т3): ocr.py without the bot. The model is reader_helpers'
FakeOpenAI answering each page by the image it was sent, so whether the
text is copied word for word is not tested here - the request, the joins,
the refusals, the daily cap and the logs are. The FST is real."""

import base64
import json
import logging
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import openai
import pytest
from bot_helpers import make_breaker
from reader_helpers import FakeOpenAI
from sqlalchemy import select

from kielikaveri import ocr, texts_core
from kielikaveri.db.folders import INBOX_NAME
from kielikaveri.db.models import Book, BookChapter, Folder
from kielikaveri.llm.breaker import BudgetExceededError
from kielikaveri.texts_core import TITLE_SCHEMA_NAME

OWNER = 1
PAGE_1 = ["Luku 1", "Kalle asui pienessä talossa meren rannalla, ja joka aamu hän"]
PAGE_2 = ["käveli rantaan katsomaan aaltoja.", "Eräänä päivänä hän löysi pullon."]
TITLE = "Калле и бутылка"


def fi(paragraphs, quality="ok") -> dict:
    return {"language": "fi", "paragraphs": paragraphs, "quality": quality}


def image(name: str) -> ocr.Image:
    return ocr.Image(name.encode(), "image/png")


def _page_of(payload: dict) -> str:
    """The test image's name: what the request carries is its base64."""
    [message] = payload["input"]
    url = message["content"][1]["image_url"]
    return base64.b64decode(url.split(",", 1)[1]).decode()


def reader(pages: dict) -> FakeOpenAI:
    """Each image name answered with its page; a value that is an
    exception is raised instead (a list: one item per call, in turn)."""

    def read(payload: dict) -> dict:
        answer = pages[_page_of(payload)]
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return FakeOpenAI(
        {ocr.SCHEMA_NAME: read, TITLE_SCHEMA_NAME: lambda p: {"title": TITLE}}, usage=(3000, 500)
    )


async def run(session_factory, fake, names, breaker=None, **kwargs) -> ocr.Saved:
    return await ocr.photo_text(
        session_factory,
        fake,
        breaker or make_breaker(),
        "gpt-test",
        OWNER,
        [image(n) for n in names],
        make_title=texts_core.title_maker(fake, make_breaker(), "gpt-test"),
        **kwargs,
    )


async def stored(session_factory) -> list[Book]:
    async with session_factory() as session:
        return list((await session.scalars(select(Book))).all())


def timeout() -> openai.APITimeoutError:
    return openai.APITimeoutError(request=MagicMock())


async def test_an_album_is_read_page_by_page_into_one_text(session_factory):
    fake = reader({"p1": fi(PAGE_1), "p2": fi(PAGE_2)})
    progress = []

    async def on_page(number, total):
        progress.append((number, total))

    saved = await run(session_factory, fake, ["p1", "p2"], on_page=on_page)

    # The request: the strict schema, the image as a data URL at "high".
    calls = fake.calls(ocr.SCHEMA_NAME)
    assert [_page_of({"input": c["input"]}) for c in calls] == ["p1", "p2"]
    request = calls[0]
    assert request["model"] == "gpt-test"
    assert request["text"]["format"]["strict"] is True
    assert request["text"]["format"]["schema"] == ocr.SCHEMA
    picture = request["input"][0]["content"][1]
    assert picture["image_url"].startswith("data:image/png;base64,")
    assert picture["detail"] == "high"
    assert progress == [(1, 2), (2, 2)]
    # One text in the inbox, named by the model; the page break joined.
    [book] = await stored(session_factory)
    async with session_factory() as session:
        [chapter] = (await session.scalars(select(BookChapter))).all()
        folder = await session.get(Folder, book.folder_id)
    assert (book.kind, book.source_lang, book.title, folder.name) == (
        "text",
        "fi",
        TITLE,
        INBOX_NAME,
    )
    assert chapter.fi_paragraphs == [
        "Luku 1",
        PAGE_1[1] + " " + PAGE_2[0],
        "Eräänä päivänä hän löysi pullon.",
    ]
    assert (saved.duplicate, saved.uncertain, saved.pages) == (False, False, 2)
    assert (saved.usage.calls, saved.usage.input, saved.usage.output) == (2, 6000, 1000)


@pytest.mark.parametrize(
    ("first", "second", "joined"),
    [
        # No sentence end, a small letter: one paragraph.
        (["ja hän"], ["käveli kotiin."], ["ja hän käveli kotiin."]),
        # A word hyphenated across the pages loses the hyphen.
        (["hän kä-"], ["veli kotiin."], ["hän käveli kotiin."]),
        # A sentence end, even inside quotes: a new paragraph.
        (["Hän sanoi: »Tule.»"], ["ja lähti."], ["Hän sanoi: »Tule.»", "ja lähti."]),
        # A capital letter: a new paragraph (a heading, a new sentence).
        (["Luku 1"], ["Kalle asui talossa."], ["Luku 1", "Kalle asui talossa."]),
        # After a comma the next page goes on even with a name (11.12.2026:
        # "…Inarissa," + "Enontekiöllä …" were two paragraphs).
        (
            ["Utsjoella, Inarissa,"],
            ["Enontekiöllä saame on virallinen kieli."],
            ["Utsjoella, Inarissa, Enontekiöllä saame on virallinen kieli."],
        ),
        # A hyphen before a capital is the word's own: kept, no space.
        (["Hän asuu Pohjois-"], ["Suomessa."], ["Hän asuu Pohjois-Suomessa."]),
        # An empty page joins nothing.
        (["ja hän"], [], ["ja hän"]),
    ],
)
def test_pages_are_joined_by_code_across_the_page_break(first, second, joined):
    assert ocr.join_pages([first, second]) == joined


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        # Two lines the model glued (11.12.2026): the space is put back.
        ("Norjan Lapissa.Saamelaisalueilla eli", "Norjan Lapissa. Saamelaisalueilla eli"),
        ("Tule!Nyt heti?Kyllä", "Tule! Nyt heti? Kyllä"),
        # Not a glued sentence: an address, an abbreviation, a time.
        ("Katso kela.fi tai U.S.A klo 12.30", "Katso kela.fi tai U.S.A klo 12.30"),
    ],
)
def test_a_sentence_glued_to_the_next_gets_its_space(raw, clean):
    assert ocr.parse_page(json.dumps(fi([raw]))).paragraphs == [clean]


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ({"language": "other", "paragraphs": ["Hello world"], "quality": "ok"}, "other"),
        ({"language": "unreadable", "paragraphs": [], "quality": "poor"}, "unreadable"),
        # "Finnish" without a single word is nothing to read.
        (fi(["123", "—"]), "unreadable"),
    ],
)
async def test_a_page_not_finnish_or_unreadable_stores_nothing(session_factory, answer, reason):
    fake = reader({"p1": answer, "p2": fi(PAGE_2)})

    with pytest.raises(ocr.NotFinnishError) as caught:
        await run(session_factory, fake, ["p1", "p2"])

    assert (caught.value.reason, caught.value.page) == (reason, 1)
    # The album stops at that page: the next one is not paid for.
    assert len(fake.calls(ocr.SCHEMA_NAME)) == 1
    assert await stored(session_factory) == []


async def test_a_failed_page_is_tried_once_more(session_factory):
    fake = reader({"p1": [timeout(), fi(PAGE_1)]})

    saved = await run(session_factory, fake, ["p1"])

    assert len(fake.calls(ocr.SCHEMA_NAME)) == 2
    assert saved.usage.calls == 2
    assert len(await stored(session_factory)) == 1


@pytest.mark.parametrize("failure", ["timeout", "broken"])
async def test_a_page_failing_twice_stores_nothing_of_the_album(session_factory, failure):
    bad = [timeout(), timeout()] if failure == "timeout" else [fi(PAGE_2) | {"language": "xx"}] * 2
    fake = reader({"p1": fi(PAGE_1), "p2": bad})

    with pytest.raises(ocr.PageFailedError) as caught:
        await run(session_factory, fake, ["p1", "p2"])

    assert caught.value.page == 2
    assert len(fake.calls(ocr.SCHEMA_NAME)) == 3
    assert await stored(session_factory) == []


async def test_the_daily_cap_counts_pages_and_refuses_an_album_whole(session_factory):
    fake = reader({"p1": fi(PAGE_1), "p2": fi(PAGE_2), "p3": fi(["Kolmas sivu on tässä."])})
    breaker = make_breaker(daily_max_calls=3)
    await run(session_factory, fake, ["p1", "p2"], breaker=breaker)
    assert breaker.daily_left(datetime.now(UTC)) == 1

    # Two pages with one left: refused before the first call, not cut off.
    with pytest.raises(BudgetExceededError):
        await run(session_factory, fake, ["p3", "p1"], breaker=breaker)
    assert len(fake.calls(ocr.SCHEMA_NAME)) == 2

    await run(session_factory, fake, ["p3"], breaker=breaker)
    assert breaker.daily_left(datetime.now(UTC)) == 0
    # A day later the pages have aged out.
    assert breaker.daily_left(datetime.now(UTC) + timedelta(hours=25)) == 3


@pytest.mark.parametrize(
    ("page", "uncertain"),
    [
        (fi(["Kalle asui pienessä talossa meren rannalla."]), False),
        (fi(["Kalle asui pienessä talossa meren rannalla."], quality="poor"), True),
        # Two of seven words the FST does not know: over 10 %.
        (fi(["Kalle asui pienesä taloxa meren rannalla tänään."]), True),
    ],
)
async def test_a_poor_page_or_many_unknown_words_is_uncertain(session_factory, page, uncertain):
    saved = await run(session_factory, reader({"p1": page}), ["p1"])

    assert saved.uncertain is uncertain


async def test_the_same_photo_again_is_the_stored_text(session_factory):
    fake = reader({"p1": fi(PAGE_2)})
    first = await run(session_factory, fake, ["p1"])

    again = await run(session_factory, fake, ["p1"])

    assert again.duplicate is True
    assert again.text["id"] == first.text["id"]
    assert len(await stored(session_factory)) == 1


async def test_the_text_never_reaches_the_log(session_factory, caplog):
    caplog.set_level(logging.DEBUG)
    fake = reader(
        {
            "p1": [timeout(), fi(PAGE_1)],
            "p2": fi(PAGE_2),
            "en": {"language": "other", "paragraphs": ["Secret english"], "quality": "ok"},
        }
    )
    await run(session_factory, fake, ["p1", "p2"])
    with pytest.raises(ocr.NotFinnishError):
        await run(session_factory, fake, ["en"])

    lines = [r.getMessage() for r in caplog.records if r.name.startswith("kielikaveri")]
    assert any(
        "event=ocr.done user_id=None outcome=saved pages=2 calls=3" in line for line in lines
    )
    assert any("event=ocr.done user_id=None outcome=other" in line for line in lines)
    for line in lines:
        for secret in ("Kalle", "rannalla", "pullon", "Secret", TITLE, "base64", "cDE"):
            assert secret not in line, (secret, line)
