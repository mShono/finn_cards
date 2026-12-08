"""Book upload hardening (review 23.11.2026, "Мелочи" М4, М5, М6, М11, М12):
parsing off the event loop, the duplicate-upload race, a conditional "no",
UTF-16 with a BOM and the honest note on English books, through the bot.
delete_unstarted_book itself is in tests/test_books.py, decode_text in
tests/test_translate.py. All texts are synthetic."""

import threading

import pytest
from sqlalchemy import func, select
from test_books import BOOK_TEXT, routed  # noqa: F401 - pytest fixture

from kielikaveri.bot import books as bot_books
from kielikaveri.db.books import chapter_by_number, queue_chapter
from kielikaveri.db.models import Book, BookChapter, ChapterStatus

EN_PARAGRAPH = "He left the house early in the morning, and nobody saw where he went. " * 6
EN_BOOK_TEXT = "\n\n".join(
    ["Title"] + [line for n in ("1", "2") for line in (f"Chapter {n}", EN_PARAGRAPH, EN_PARAGRAPH)]
)


async def _books(factory) -> list[Book]:
    async with factory() as session:
        return list((await session.scalars(select(Book))).all())


async def _chapter_count(factory) -> int:
    async with factory() as session:
        return await session.scalar(select(func.count()).select_from(BookChapter))


# --- М4: parsing off the event loop -------------------------------------------


async def test_decode_split_and_hash_run_in_one_worker_thread(routed, monkeypatch):  # noqa: F811
    threads = {}

    def spy(name, real):
        def wrapper(*args, **kwargs):
            threads[name] = threading.current_thread()
            return real(*args, **kwargs)

        return wrapper

    for name in ("decode_text", "split_book", "text_hash", "file_lang"):
        monkeypatch.setattr(bot_books, name, spy(name, getattr(bot_books, name)))

    [reply] = await routed.upload()

    assert "глав - 3" in reply.text
    assert set(threads) == {"decode_text", "split_book", "text_hash", "file_lang"}
    assert len(set(threads.values())) == 1
    assert threading.main_thread() not in threads.values()


# --- М5: the same file twice at once --------------------------------------------


async def test_duplicate_upload_race_answers_already_uploaded(
    routed,  # noqa: F811
    session_factory,
    monkeypatch,
):
    await routed.upload()
    [stored] = await _books(session_factory)

    # The second upload's find_book ran before the first one committed:
    # it saw nothing, so the unique index is what stops it.
    real_find_book = bot_books.find_book
    calls = []

    async def late_find_book(session, user_id, source_hash):
        calls.append(source_hash)
        if len(calls) == 1:
            return None
        return await real_find_book(session, user_id, source_hash)

    monkeypatch.setattr(bot_books, "find_book", late_find_book)

    [reply] = await routed.upload("копия.txt")

    assert len(calls) == 2
    assert reply.text.startswith(f"Эта книга уже загружена как «{stored.title}».")
    # Chapter 1 is still pending: the same question as an ordinary repeat.
    buttons = [b.callback_data for b in reply.reply_markup.inline_keyboard[0]]
    assert buttons == [f"book:yes:{stored.id}", f"book:no:{stored.id}"]
    assert [b.id for b in await _books(session_factory)] == [stored.id]
    assert await _chapter_count(session_factory) == 3


async def test_integrity_error_that_is_not_a_duplicate_is_raised(
    routed,  # noqa: F811
    session_factory,
    monkeypatch,
):
    async def nothing(session, user_id, source_hash):
        return None

    monkeypatch.setattr(bot_books, "find_book", nothing)
    await routed.upload()

    # find_book never finds it, so the IntegrityError can't be explained
    # as a duplicate - it must not be swallowed.
    with pytest.raises(Exception, match="IntegrityError|UNIQUE"):
        await routed.upload("копия.txt")
    assert len(await _books(session_factory)) == 1


# --- М6: "no" deletes only an unstarted book ----------------------------------


async def test_no_after_chapter_one_was_queued_keeps_the_book(routed, session_factory):  # noqa: F811
    await routed.upload()
    [book] = await _books(session_factory)
    # "Yes" from another message landed first.
    async with session_factory() as session:
        first = await chapter_by_number(session, book.id, 1)
        assert await queue_chapter(session, first.id)
        await session.commit()

    replies = await routed.tap(f"book:no:{book.id}")

    assert not any("удалила" in r.text for r in replies)
    assert [b.id for b in await _books(session_factory)] == [book.id]
    assert await _chapter_count(session_factory) == 3
    async with session_factory() as session:
        first = await chapter_by_number(session, book.id, 1)
    assert first.status is ChapterStatus.queued


# --- М11: UTF-16 with a byte order mark ---------------------------------------


async def test_utf16_upload_is_stored(routed, session_factory):  # noqa: F811
    routed.content["bytes"] = BOOK_TEXT.encode("utf-16")  # BOM + native order

    [reply] = await routed.upload()

    assert "глав - 3" in reply.text
    [book] = await _books(session_factory)
    assert book.source_lang == "ru"


# --- М12: English books are taken, with an honest note -------------------------


async def test_english_book_is_stored_with_a_note_also_on_a_duplicate(
    routed,  # noqa: F811
    session_factory,
):
    routed.content["bytes"] = EN_BOOK_TEXT.encode()

    [reply] = await routed.upload()
    [again] = await routed.upload("again.txt")

    [book] = await _books(session_factory)
    assert book.source_lang == "en"
    assert bot_books.ENGLISH_NOTE in reply.text
    assert "Перевести на финский?" in reply.text
    buttons = [b.callback_data for b in reply.reply_markup.inline_keyboard[0]]
    assert buttons == [f"book:yes:{book.id}", f"book:no:{book.id}"]
    assert "уже загружена" in again.text
    assert bot_books.ENGLISH_NOTE in again.text


async def test_russian_book_has_no_english_note(routed):  # noqa: F811
    [reply] = await routed.upload()

    assert bot_books.ENGLISH_NOTE not in reply.text
