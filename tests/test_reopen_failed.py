"""Opening chapter N queues N+1 only while it is pending; a failed N+1 is
retried by the bot's button alone (plan 2026-11-20-kirjakaveri-reader,
review item И2)."""

from unittest.mock import MagicMock

import pytest
from aiohttp.test_utils import TestClient, TestServer
from bot_helpers import make_settings
from sqlalchemy import update
from test_reader import BOOK_TEXT, FI, OWNER, TOKEN, header

from kielikaveri.db.books import chapter_by_number, mark_opened, store_book
from kielikaveri.db.models import BookChapter, ChapterStatus
from kielikaveri.reader.app import make_app
from kielikaveri.translate.chapters import split_book


async def _set_status(session_factory, book_id, number, status, **values):
    async with session_factory() as session:
        await session.execute(
            update(BookChapter)
            .where(BookChapter.book_id == book_id, BookChapter.number == number)
            .values(status=status, **values)
        )
        await session.commit()


@pytest.fixture
async def book_id(session_factory):
    """A three-chapter book of OWNER's: chapter 1 done, chapter 2 failed."""
    async with session_factory() as session:
        book = await store_book(session, OWNER, "Kirja", BOOK_TEXT, split_book(BOOK_TEXT))
        await session.commit()
    await _set_status(session_factory, book.id, 1, ChapterStatus.done, fi_paragraphs=FI)
    await _set_status(session_factory, book.id, 2, ChapterStatus.failed)
    return book.id


@pytest.fixture
def translator():
    return MagicMock()


@pytest.fixture
async def client(session_factory, translator):
    settings = make_settings(bot_token=TOKEN, whitelist_user_ids=str(OWNER))
    async with TestClient(TestServer(make_app(session_factory, settings, translator))) as client:
        yield client


async def _chapter(session_factory, book_id, number) -> BookChapter:
    async with session_factory() as session:
        return await chapter_by_number(session, book_id, number)


async def test_mark_opened_leaves_a_failed_next_chapter_alone(session_factory, book_id):
    async with session_factory() as session:
        first = await chapter_by_number(session, book_id, 1)
        assert await mark_opened(session, first) is None
        assert first.opened_at is not None
        await session.commit()
    assert (await _chapter(session_factory, book_id, 2)).status is ChapterStatus.failed


@pytest.mark.parametrize(
    ("next_status", "opens", "shown", "after", "wakes"),
    [
        # Reopened twice: a failed next chapter is retried by the bot's
        # button alone, never by reading (И2).
        (ChapterStatus.failed, 2, "failed", ChapterStatus.failed, 0),
        (ChapterStatus.pending, 1, "queued", ChapterStatus.queued, 1),
    ],
    ids=["failed-is-left-alone", "pending-is-queued"],
)
async def test_opening_a_chapter_queues_the_next_only_while_it_is_pending(
    client, session_factory, book_id, translator, next_status, opens, shown, after, wakes
):
    await _set_status(session_factory, book_id, 2, next_status)
    first = await _chapter(session_factory, book_id, 1)
    for _ in range(opens):
        response = await client.get(f"/api/chapters/{first.id}", headers=header())
        assert response.status == 200
        assert (await response.json())["next"]["status"] == shown
    assert (await _chapter(session_factory, book_id, 2)).status is after
    assert translator.wake.call_count == wakes
