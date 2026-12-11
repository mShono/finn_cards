"""Photos in the bot (plan 2026-11-20-kirjakaveri-reader, "П11", Т3):
bot/photos.py through bot/main.py's real Dispatcher. Reading and storing
are tested in test_ocr.py; here - what is taken, the album, the answer
and its buttons, the caption, the refusals and the log. OpenAI is
reader_helpers' fake: a page is answered by its file id."""

import asyncio
import base64
import io
import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlsplit

import openai
import pytest
from aiogram import Bot
from aiogram.exceptions import TelegramNetworkError
from aiogram.methods import DeleteMessage, EditMessageText, SendMessage
from aiogram.types import Chat, Document, InlineKeyboardMarkup, PhotoSize, Update
from aiogram.types import Message as TgMessage
from bot_helpers import RecordingSession, make_settings, routed_dispatcher, tg_user
from conftest import add_users, copy_db
from reader_helpers import FakeOpenAI
from sqlalchemy import select
from test_instructions import answer

from kielikaveri import ocr
from kielikaveri.bot import instructions as bot_instructions
from kielikaveri.bot import photos
from kielikaveri.bot import texts as bot_texts
from kielikaveri.bot.handlers import HELP_TEXT
from kielikaveri.db.engine import make_engine, make_session_factory
from kielikaveri.db.models import Book, BookChapter, Folder
from kielikaveri.instructions import INTENT_SCHEMA_NAME, MOVE, TEXT_ACTION
from kielikaveri.llm.breaker import UserBreakers
from kielikaveri.texts_core import TITLE_SCHEMA_NAME

READER_URL = "https://reader.example/app?v=3"
TITLE = "Калле у моря"
PAGES = {
    "p1": ["Kalle asui pienessä talossa meren rannalla, ja joka aamu hän"],
    "p2": ["käveli rantaan katsomaan aaltoja."],
    "p3": ["Eräänä päivänä hän löysi pullon."],
}
OTHER = {"language": "other", "paragraphs": ["Hello"], "quality": "ok"}
UNREADABLE = {"language": "unreadable", "paragraphs": [], "quality": "poor"}


# The pages as the model reads them now: a test may replace one.
PAGES_NOW: dict = {}


def page_answer(payload: dict) -> dict:
    """The page by its file id (the image's bytes, see the download)."""
    url = payload["input"][0]["content"][1]["image_url"]
    found = PAGES_NOW[base64.b64decode(url.split(",", 1)[1]).decode()]
    if isinstance(found, Exception):
        raise found
    if isinstance(found, dict):
        return found
    return {"language": "fi", "paragraphs": found, "quality": "ok"}


@pytest.fixture
async def session_factory(db_template, tmp_path):
    engine = make_engine(copy_db(db_template, tmp_path / "test.db"))
    factory = make_session_factory(engine)
    await add_users(factory, 1)
    yield factory
    await engine.dispose()


@pytest.fixture
async def bot(session_factory, monkeypatch):
    PAGES_NOW.clear()
    PAGES_NOW.update(PAGES)
    instruction = {"answer": answer(kind=TEXT_ACTION, action=MOVE, folder="YKI")}
    fake = FakeOpenAI(
        {
            ocr.SCHEMA_NAME: page_answer,
            TITLE_SCHEMA_NAME: lambda p: {"title": TITLE},
            INTENT_SCHEMA_NAME: lambda p: instruction["answer"],
        }
    )
    monkeypatch.setattr(photos, "make_client", lambda *a, **k: fake)
    monkeypatch.setattr(bot_instructions, "make_client", lambda *a, **k: fake)
    monkeypatch.setattr(bot_texts, "make_client", lambda *a, **k: fake)
    monkeypatch.setattr(photos, "ALBUM_PAUSE", 0.05)
    download = AsyncMock(side_effect=lambda file, *a, **k: io.BytesIO(file.file_id.encode()))
    monkeypatch.setattr(Bot, "download", download)
    dp = routed_dispatcher()
    telegram = RecordingSession()
    tg_bot = Bot(token="42:TEST", session=telegram)
    state = SimpleNamespace(
        settings=make_settings(reader_url=READER_URL),
        # As bot/main.py passes them: per user (Р1).
        breakers=UserBreakers(60, timedelta(minutes=10)),
        ocr_breakers=UserBreakers(60, timedelta(minutes=10), daily_max_calls=60),
    )
    counter = {"id": 0}

    async def feed(*messages: TgMessage) -> list:
        since = len(telegram.sent)
        await asyncio.gather(
            *(
                dp.feed_update(
                    tg_bot,
                    Update(update_id=m.message_id, message=m),
                    session_factory=session_factory,
                    settings=state.settings,
                    breakers=state.breakers,
                    ocr_breakers=state.ocr_breakers,
                    translator=None,
                )
                for m in messages
            )
        )
        return telegram.sent[since:]

    def message(**fields) -> TgMessage:
        counter["id"] += 1
        return TgMessage(
            message_id=counter["id"],
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
            from_user=tg_user(),
            **fields,
        )

    def photo(name: str, caption=None, album=None, size=200_000) -> TgMessage:
        sizes = [
            PhotoSize(file_id=f"small-{name}", file_unique_id="s", width=90, height=120),
            PhotoSize(file_id=name, file_unique_id="b", width=1536, height=2048, file_size=size),
        ]
        return message(photo=sizes, caption=caption, media_group_id=album)

    def document(name: str, mime: str, file_name: str, size=300_000) -> TgMessage:
        doc = Document(
            file_id=name, file_unique_id="u", file_name=file_name, mime_type=mime, file_size=size
        )
        return message(document=doc)

    yield SimpleNamespace(
        feed=feed,
        photo=photo,
        document=document,
        fake=fake,
        state=state,
        download=download,
        instruction=instruction,
        message=message,
    )


def replies(sent: list) -> list[SendMessage]:
    return [m for m in sent if isinstance(m, SendMessage)]


def buttons(reply: SendMessage) -> list:
    assert isinstance(reply.reply_markup, InlineKeyboardMarkup)
    return [b for row in reply.reply_markup.inline_keyboard for b in row]


async def books(session_factory) -> list[Book]:
    async with session_factory() as session:
        return list((await session.scalars(select(Book))).all())


async def paragraphs(session_factory) -> list[str]:
    async with session_factory() as session:
        [chapter] = (await session.scalars(select(BookChapter))).all()
    return chapter.fi_paragraphs


async def test_a_photo_becomes_a_text_with_open_and_check_buttons(bot, session_factory):
    sent = await bot.feed(bot.photo("p3"))

    [progress, reply] = replies(sent)
    assert progress.text == "Распознаю 1/1…"
    assert any(isinstance(m, DeleteMessage) for m in sent)
    [book] = await books(session_factory)
    assert reply.text == f"📄 Сохранила «{TITLE}» во Входящие"
    opened, check = buttons(reply)
    assert opened.text == "📖 Открыть"
    assert check.text == "✍️ Проверить распознанное"
    for button, screen in ((opened, "text"), (check, "text-edit")):
        query = parse_qs(urlsplit(button.web_app.url).query)
        assert query == {"v": ["3"], "screen": [screen], "id": [book.id]}
    # The largest size was read.
    assert bot.download.await_args.args[0].file_id == "p3"


async def test_an_album_is_one_text_with_its_pages_in_order(bot, session_factory):
    album = [bot.photo(name, album="g1") for name in ("p1", "p2", "p3")]

    # Telegram may deliver the pages out of order: their ids keep it.
    sent = await bot.feed(album[1], album[0], album[2])

    [progress, reply] = replies(sent)
    assert progress.text == "Распознаю 1/3…"
    edits = [m.text for m in sent if isinstance(m, EditMessageText)]
    assert edits == ["Распознаю 2/3…", "Распознаю 3/3…"]
    assert reply.text.startswith("📄 Сохранила")
    assert len(await books(session_factory)) == 1
    assert await paragraphs(session_factory) == [
        PAGES["p1"][0] + " " + PAGES["p2"][0],
        PAGES["p3"][0],
    ]


async def test_an_image_file_is_read_and_a_txt_is_still_a_book_or_text(bot, session_factory):
    [_, reply] = replies(await bot.feed(bot.document("p3", "image/png", "sivu.png")))

    assert reply.text.startswith("📄 Сохранила")
    assert bot.fake.calls(ocr.SCHEMA_NAME)[0]["input"][0]["content"][1]["image_url"].startswith(
        "data:image/png;base64,"
    )
    # A .txt goes past this router to bot/books.py: no page is read.
    bot.download.side_effect = lambda *a, **k: io.BytesIO(
        "Kalle asui pienessä talossa meren rannalla koko ikänsä.".encode()
    )
    await bot.feed(bot.document("t", "text/plain", "teksti.txt"))
    assert len(bot.fake.calls(ocr.SCHEMA_NAME)) == 1
    assert len(await books(session_factory)) == 2


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        # Refused by Telegram's file_size, before any download.
        (lambda b: b.photo("p1", size=11_000_000), "Картинка слишком большая: беру до 10 МБ."),
        (lambda b: b.document("p1", "image/heic", "IMG.HEIC"), photos.FORMAT_TEXT),
    ],
)
async def test_a_big_or_unknown_image_is_refused_before_download(
    bot, session_factory, make, expected
):
    [reply] = replies(await bot.feed(make(bot)))

    assert reply.text == expected
    bot.download.assert_not_awaited()
    assert bot.fake.requests == []


async def test_a_russian_caption_is_an_instruction_about_this_text(bot, session_factory):
    async with session_factory() as session:
        session.add(Folder(user_id=1, name="YKI"))
        await session.commit()
    album = [bot.photo("p1", album="g2"), bot.photo("p2", album="g2", caption="положи в папку YKI")]

    sent = await bot.feed(*album)

    assert replies(sent)[-1].text == f"📁 «{TITLE}» - в папке «YKI»."
    [book] = await books(session_factory)
    async with session_factory() as session:
        assert (await session.get(Folder, book.folder_id)).name == "YKI"


async def test_a_caption_not_in_russian_is_ignored(bot, session_factory):
    [_, reply] = replies(await bot.feed(bot.photo("p3", caption="sivu 12")))

    assert reply.text.startswith("📄 Сохранила")
    assert bot.fake.calls(INTENT_SCHEMA_NAME) == []


@pytest.mark.parametrize(
    ("page", "expected"),
    [
        (OTHER, "На странице 2 не финский текст - ничего не сохранила. Распознаю только финский."),
        (
            UNREADABLE,
            "На странице 2 не смогла прочитать текст - ничего не сохранила. Пришли фото почётче.",
        ),
    ],
)
async def test_a_page_not_finnish_or_unreadable_is_said_and_nothing_stored(
    bot, session_factory, page, expected
):
    PAGES_NOW["p2"] = page

    sent = await bot.feed(bot.photo("p1", album="g3"), bot.photo("p2", album="g3"))

    assert replies(sent)[-1].text == expected
    assert await books(session_factory) == []


async def test_a_page_failing_twice_asks_to_send_again(bot, session_factory):
    PAGES_NOW["p1"] = openai.APITimeoutError(request=MagicMock())

    sent = await bot.feed(bot.photo("p1"))

    assert replies(sent)[-1].text == (
        "Не получилось распознать фото - ничего не сохранила. Пришли ещё раз."
    )
    assert await books(session_factory) == []


async def test_the_daily_cap_is_said_and_an_album_over_it_is_refused_whole(bot, session_factory):
    bot.state.ocr_breakers = UserBreakers(60, timedelta(minutes=10), daily_max_calls=2)
    bot.state.settings = make_settings(reader_url=READER_URL, ocr_daily_max_pages=2)
    await bot.feed(bot.photo("p3"))

    album = await bot.feed(bot.photo("p1", album="g4"), bot.photo("p2", album="g4"))
    assert replies(album)[-1].text == (
        "Дневной предел распознавания - 2 страниц, на сегодня осталось 1. "
        "Пришли меньше страниц или завтра."
    )
    await bot.feed(bot.photo("p1"))
    [*_, spent] = replies(await bot.feed(bot.photo("p2")))
    assert spent.text == "Дневной предел распознавания (2 страниц) исчерпан, пришли завтра."
    assert len(bot.fake.calls(ocr.SCHEMA_NAME)) == 2
    assert len(await books(session_factory)) == 2


async def test_many_unknown_words_ask_to_check(bot, session_factory):
    PAGES_NOW["p1"] = {
        "language": "fi",
        "paragraphs": ["Kalle asui pienesä taloxa meren rannalla."],
        "quality": "ok",
    }

    [_, reply] = replies(await bot.feed(bot.photo("p1")))

    assert reply.text == (
        f"📄 Сохранила «{TITLE}» во Входящие\nМного неуверенных мест - проверь распознанное."
    )


async def test_without_openai_a_photo_is_not_downloaded(bot, session_factory):
    bot.state.settings = make_settings(openai_api_key="", reader_url=READER_URL)

    [reply] = replies(await bot.feed(bot.photo("p1")))

    assert reply.text == "Распознать не могу - не настроен OpenAI."
    bot.download.assert_not_awaited()


async def test_help_tells_about_photos(bot):
    assert "фото страницы с финским текстом" in HELP_TEXT
    assert "подписью к файлу книги или к фото" in HELP_TEXT


async def test_the_text_caption_and_file_ids_never_reach_the_log(bot, session_factory, caplog):
    caplog.set_level(logging.DEBUG)
    PAGES_NOW["p2"] = OTHER

    await bot.feed(bot.photo("p1", album="g5", caption="положи в папку Секрет"))
    await bot.feed(bot.photo("p2"))

    lines = [
        r.getMessage()
        for r in caplog.records
        if "event=update_received.detail" not in r.getMessage()
        and (r.name.startswith(("kielikaveri", "finn_cards")) or r.levelno >= logging.INFO)
    ]
    assert any("event=ocr.done user_id=1 outcome=saved pages=1" in line for line in lines)
    assert any("event=ocr.done user_id=1 outcome=other" in line for line in lines)
    for line in lines:
        for secret in ("Kalle", "rannalla", "Hello", TITLE, "Секрет", "YKI", "p1", "p2"):
            assert secret not in line, (secret, line)


async def test_a_failed_download_asks_to_send_again(bot, session_factory):
    bot.download.side_effect = TelegramNetworkError(method=MagicMock(), message="timeout")

    sent = await bot.feed(bot.photo("p1"))

    assert replies(sent)[-1].text == (
        "Не получилось распознать фото - ничего не сохранила. Пришли ещё раз."
    )
    assert bot.fake.requests == []
