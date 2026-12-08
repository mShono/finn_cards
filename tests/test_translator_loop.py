"""The translator's loop outlives what goes wrong around a chapter: a locked
database at the final write, a book deleted mid-translation, and a task that
dies anyway is logged at once (plan 2026-11-20-kirjakaveri-reader, И1)."""

import asyncio

import pytest
from conftest import delete_book
from sqlalchemy.exc import OperationalError
from test_books import (
    GUIDE,
    KNOWN,
    NO_ISSUES,
    PARAGRAPH,
    _chapter,
    _claimed,
    _stored,
    _wait_for,
    make_translator,
    translation,
)

from kielikaveri.db.books import queue_chapter
from kielikaveri.db.models import BookChapter, ChapterStatus
from kielikaveri.translate import fst_check, worker

FIRST = (GUIDE, translation((0, "Hän meni."), (1, "Talo.")), NO_ISSUES)
# Another book, one paragraph per chapter; chapter 1's guide, translation, review.
OTHER_BOOK_TEXT = f"Toinen\n\n1\n\n{PARAGRAPH}\n\n2\n\n{PARAGRAPH}"
OTHER = (GUIDE, translation((0, "Talo.")), NO_ISSUES)
SECRET = "Hän meni."


@pytest.fixture(autouse=True)
def known_words(monkeypatch):
    monkeypatch.setattr(fst_check, "lemmatize", lambda w: [w] if w.lower() in KNOWN else [])


@pytest.fixture(autouse=True)
def no_pauses(monkeypatch):
    monkeypatch.setattr(worker, "_STORE_RETRY_SECONDS", 0)
    monkeypatch.setattr(worker, "_LOOP_ERROR_PAUSE_SECONDS", 0)


def locked() -> OperationalError:
    # Like the real one, its parameters carry the chapter's text.
    return OperationalError("UPDATE book_chapters", {"fi": SECRET}, Exception("database is locked"))


def flaky_store(session_factory, failures):
    """A session factory whose commits of a chapter row (the final write)
    fail with "database is locked" the first `failures` times."""
    left = {"n": failures}

    def factory():
        session = session_factory()
        real_commit = session.commit

        async def commit():
            if left["n"] and any(isinstance(o, BookChapter) for o in session.dirty):
                left["n"] -= 1
                raise locked()
            await real_commit()

        session.commit = commit
        return session

    return factory


async def _queue(session_factory, book_id, number) -> None:
    chapter = await _chapter(session_factory, book_id, number)
    async with session_factory() as session:
        await queue_chapter(session, chapter.id)
        await session.commit()


async def _delete(session_factory, book_id) -> None:
    async with session_factory() as session:
        await delete_book(session, book_id)
        await session.commit()


async def _stop(task) -> None:
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_locked_final_write_is_retried(session_factory):
    book_id = await _stored(session_factory)
    chapter_id = await _claimed(session_factory, book_id, 1)
    translator, _, notify = make_translator(flaky_store(session_factory, 2), *FIRST)

    await translator.translate_one(chapter_id)

    chapter = await _chapter(session_factory, book_id, 1)
    assert chapter.status is ChapterStatus.done
    assert chapter.fi_paragraphs == ["Hän meni.", "Talo."]
    assert notify.await_args.args[0].status is ChapterStatus.done


async def test_book_deleted_during_translation_does_not_kill_the_loop(session_factory, caplog):
    caplog.set_level("INFO", logger="kielikaveri")
    book_id = await _stored(session_factory)
    other_id = await _stored(session_factory, user_id=2, text=OTHER_BOOK_TEXT)
    await _queue(session_factory, book_id, 1)
    translator, client, notify = make_translator(session_factory)
    answers = iter([*FIRST, *OTHER])

    async def create(**kwargs):
        answer = next(answers)
        if answer is FIRST[1]:  # the user taps "Нет" while chapter 1 translates
            await _delete(session_factory, book_id)
            await _queue(session_factory, other_id, 1)
            translator.wake()
        return answer

    client.responses.create.side_effect = create
    task = asyncio.create_task(translator.run())
    try:
        await _wait_for(lambda: notify.await_count == 1)
    finally:
        await _stop(task)

    assert notify.await_args.args[0].user_id == 2
    assert (await _chapter(session_factory, other_id, 1)).status is ChapterStatus.done
    assert "event=translate.chapter_gone" in caplog.text
    assert "stage=store" in caplog.text
    assert "event=translate.loop_error" not in caplog.text


async def test_book_deleted_before_its_guide_is_stored(session_factory, caplog):
    caplog.set_level("INFO", logger="kielikaveri")
    book_id = await _stored(session_factory)
    chapter_id = await _claimed(session_factory, book_id, 1)
    translator, client, notify = make_translator(session_factory)

    async def create(**kwargs):
        await _delete(session_factory, book_id)
        return GUIDE

    client.responses.create.side_effect = create

    await translator.translate_one(chapter_id)

    assert client.responses.create.await_count == 1
    notify.assert_not_awaited()
    assert "stage=guide" in caplog.text


async def test_vanished_chapter_is_skipped(session_factory, caplog):
    caplog.set_level("INFO", logger="kielikaveri")
    translator, client, notify = make_translator(session_factory)

    await translator.translate_one("no-such-chapter")

    client.responses.create.assert_not_awaited()
    notify.assert_not_awaited()
    assert "event=translate.chapter_gone chapter_id=no-such-chapter stage=start" in caplog.text


async def test_a_cancelled_task_is_not_reported(session_factory, caplog):
    translator, _, _ = make_translator(session_factory)
    task = translator.start()
    await asyncio.sleep(0)

    await _stop(task)
    await asyncio.sleep(0)

    assert "event=translate.task_died" not in caplog.text


def test_a_task_that_returns_is_reported(caplog):
    async def returns():
        return None

    async def main():
        task = asyncio.create_task(returns(), name="translator")
        await task
        worker.log_task_death(task)

    asyncio.run(main())

    assert "event=translate.task_died task=translator reason=returned" in caplog.text
