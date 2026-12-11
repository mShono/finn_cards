"""EPUB and FB2 uploads through bot/main.py's real Dispatcher (plan
2026-11-20-kirjakaveri-reader, "Ф1"): what is new against a .txt - the
formats, the title from the metadata, the refusals, the size cap and the
format in the log. Parsing itself is in tests/test_ebook.py; everything
after the parse is shared with a .txt and tested there (tests/test_books.py,
tests/test_bot_texts.py). All files are synthetic."""

import logging
import threading

import pytest
from aiogram import Bot
from ebook_helpers import PARAGRAPH, epub, fb2, li, nav, p, section, xhtml, zipped
from sqlalchemy import select
from test_books import routed  # noqa: F401 - pytest fixture

from kielikaveri.bot import books as bot_books
from kielikaveri.db.models import Book, BookChapter
from kielikaveri.translate.chapters import MAX_CHAPTERS

FB2_BOOK = fb2(section("Глава 1", p(), p()) + section("Глава 2", p(), p()), title="Том и Гек")
EPUB_BOOK = epub(
    {
        "one.xhtml": xhtml(f"<h1>Глава 1</h1><p>{PARAGRAPH}</p><p>{PARAGRAPH}</p>"),
        "two.xhtml": xhtml(f"<h1>Глава 2</h1><p>{PARAGRAPH}</p><p>{PARAGRAPH}</p>"),
    },
    title="Том и Гек",
    nav_doc=nav(li("Глава 1", "text/one.xhtml") + li("Глава 2", "text/two.xhtml")),
)


async def _books(factory) -> list[Book]:
    async with factory() as session:
        return list((await session.scalars(select(Book))).all())


async def _chapter_titles(factory, book_id) -> list[str]:
    async with factory() as session:
        rows = await session.scalars(
            select(BookChapter).where(BookChapter.book_id == book_id).order_by(BookChapter.number)
        )
        return [row.title for row in rows]


@pytest.mark.parametrize(
    ("file_name", "mime_type", "raw", "file_format"),
    [
        ("tom.fb2", "application/octet-stream", FB2_BOOK, "fb2"),
        ("tom.fb2.zip", "application/zip", zipped({"tom.fb2": FB2_BOOK}), "fb2.zip"),
        ("tom.epub", "application/epub+zip", EPUB_BOOK, "epub"),
    ],
)
async def test_an_ebook_is_a_book_titled_from_its_metadata(
    routed,  # noqa: F811
    session_factory,
    caplog,
    file_name,
    mime_type,
    raw,
    file_format,
):
    caplog.set_level(logging.INFO, logger="kielikaveri")
    routed.content["bytes"] = raw

    [reply] = await routed.upload(file_name, mime_type, file_size=len(raw))

    [book] = await _books(session_factory)
    assert book.title == "Том и Гек"
    assert await _chapter_titles(session_factory, book.id) == ["Глава 1", "Глава 2"]
    assert reply.text.startswith("Книга «Том и Гек»: глав - 2")
    log = "\n".join(r.getMessage() for r in caplog.records)
    assert f"event=book.stored book_id={book.id} format={file_format} " in log
    assert "ушёл" not in log and "Том и Гек" not in log


async def test_a_finnish_ebook_is_a_text_in_the_inbox(routed, session_factory):  # noqa: F811
    finnish = "Huomenna sataa lunta koko päivän, joten ota lämmin takki mukaan."
    routed.content["bytes"] = fb2(section("Luku 1", p(finnish)) + section("Luku 2", p(finnish)))
    routed.context["settings"] = routed.context["settings"].model_copy(
        update={"openai_api_key": ""}
    )

    [reply] = await routed.upload("kirja.fb2", "application/x-fictionbook+xml")

    [text] = await _books(session_factory)
    assert text.kind == "text"
    assert reply.text.startswith("📄 Сохранила")


def _drm_epub() -> bytes:
    encryption = (
        '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
        'xmlns:enc="http://www.w3.org/2001/04/xmlenc#"><enc:EncryptedData>'
        '<enc:EncryptionMethod Algorithm="http://www.w3.org/2001/04/xmlenc#aes128-cbc"/>'
        "</enc:EncryptedData></encryption>"
    )
    return epub({"one.xhtml": xhtml("<p>x</p>")}, extra={"META-INF/encryption.xml": encryption})


@pytest.mark.parametrize(
    ("file_name", "raw", "answer", "reason"),
    [
        ("kirja.epub", b"PK\x03\x04broken", bot_books.BROKEN_BOOK_TEXT, "bad_zip"),
        ("kirja.epub", _drm_epub(), bot_books.DRM_TEXT, "drm"),
        ("kirja.fb2", b"<FictionBook>" * 200 + b"<p/>", bot_books.TOO_LARGE_BOOK_TEXT, "too_deep"),
    ],
    ids=["broken", "drm", "too_large"],
)
async def test_a_bad_ebook_is_refused_in_words_and_nothing_is_stored(
    routed,  # noqa: F811
    session_factory,
    caplog,
    file_name,
    raw,
    answer,
    reason,
):
    caplog.set_level(logging.INFO, logger="kielikaveri")
    routed.content["bytes"] = raw

    [reply] = await routed.upload(file_name, "application/octet-stream")

    assert reply.text == answer
    assert await _books(session_factory) == []
    assert f"event=book.refused format={file_name.split('.')[-1]} reason={reason}" in caplog.text


async def test_an_ebook_has_its_own_size_cap(routed):  # noqa: F811
    """Over a .txt's cap is fine for an EPUB (pictures); over the EPUB cap
    is refused by the declared size, never downloaded."""
    settings = routed.context["settings"]
    download = Bot.download  # the fixture's AsyncMock
    routed.content["bytes"] = EPUB_BOOK

    [taken] = await routed.upload(
        "tom.epub", "application/epub+zip", file_size=settings.max_book_bytes + 1
    )
    [refused] = await routed.upload(
        "iso.epub", "application/epub+zip", file_size=settings.max_ebook_bytes + 1
    )

    assert taken.text.startswith("Книга «Том и Гек»")
    assert refused.text == "Файл слишком большой: больше 20 МБ."
    assert download.call_count == 1


async def test_an_ebook_is_parsed_off_the_event_loop(routed, monkeypatch):  # noqa: F811
    threads = {}

    def spy(name, real):
        def wrapper(*args, **kwargs):
            threads[name] = threading.current_thread()
            return real(*args, **kwargs)

        return wrapper

    for name in ("parse_ebook", "file_lang", "text_hash"):
        monkeypatch.setattr(bot_books, name, spy(name, getattr(bot_books, name)))
    routed.content["bytes"] = EPUB_BOOK

    await routed.upload("tom.epub", "application/epub+zip")

    assert set(threads) == {"parse_ebook", "file_lang", "text_hash"}
    assert len(set(threads.values())) == 1
    assert threading.main_thread() not in threads.values()


async def test_an_ebook_with_too_many_chapters_is_refused_without_blaming_page_numbers(
    routed,  # noqa: F811
    session_factory,
):
    chapters = "".join(section(f"Глава {n}", p()) for n in range(MAX_CHAPTERS + 1))
    routed.content["bytes"] = fb2(chapters)

    [reply] = await routed.upload("iso.fb2", "application/x-fictionbook+xml")

    assert reply.text == bot_books.EBOOK_TOO_MANY_CHAPTERS_TEXT.format(
        count=MAX_CHAPTERS + 1, limit=MAX_CHAPTERS
    )
    assert await _books(session_factory) == []
