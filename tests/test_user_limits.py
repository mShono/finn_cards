"""Limits per user (plan 2026-11-20-kirjakaveri-reader, Р1): one user's
spent window or day never stops another's OpenAI calls - in the bot, its
photos, the reader and the book translator - and every line about tokens
says whose they were."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer
from reader_helpers import OWNER, STRANGER, build_app
from test_books import _chapter, _stored, _wait_for, make_translator
from test_middleware import make_update
from test_reader import chapters, header, word_body  # noqa: F401 - fixture among them
from test_reader_lookup import lookup_openai
from test_translator_hardening import FIRST, _stop
from test_translator_loop import OTHER, OTHER_BOOK_TEXT

from kielikaveri.bot.middleware import WhitelistMiddleware
from kielikaveri.db.books import queue_chapter
from kielikaveri.db.models import ChapterStatus
from kielikaveri.llm.breaker import BudgetExceededError, CircuitOpenError, UserBreakers
from kielikaveri.reader.app import READER_BREAKERS

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)


def spend(breaker, calls: int = 1) -> None:
    for _ in range(calls):
        breaker.check(datetime.now(UTC))


# --- the registry ----------------------------------------------------------------------


def test_one_users_spent_day_and_window_leave_the_others_untouched():
    daily = UserBreakers(100, timedelta(minutes=10), daily_max_calls=2)
    rate = UserBreakers(2, timedelta(minutes=10))
    for breakers, error in ((daily, BudgetExceededError), (rate, CircuitOpenError)):
        a = breakers.for_user(OWNER)
        a.check(NOW)
        a.check(NOW)
        with pytest.raises(error):
            a.check(NOW)
        # Same limits for B, counted apart.
        b = breakers.for_user(STRANGER)
        b.check(NOW)
        b.check(NOW)
        with pytest.raises(error):
            b.check(NOW)
        # The same breaker each time: a fresh one per call could never trip.
        assert breakers.for_user(OWNER) is a


def test_a_trip_is_logged_with_whose_limit_it_was(caplog):
    breaker = UserBreakers(1, timedelta(minutes=10), daily_max_calls=5).for_user(STRANGER)
    breaker.check(NOW)
    with pytest.raises(CircuitOpenError):
        breaker.check(NOW)
    assert f"event=breaker.trip max_calls=1 window_minutes=0:10:00 user_id={STRANGER}" in (
        caplog.text
    )


# --- the bot and its photos ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("registry", "name"), [("breakers", "breaker"), ("ocr_breakers", "ocr_breaker")]
)
async def test_the_bot_hands_each_sender_their_own_breaker(session_factory, registry, name):
    """bot/main.py passes UserBreakers; WhitelistMiddleware gives the handler
    the sender's own as `breaker` (texts, instructions) and `ocr_breaker`
    (photos). A spent, B's handler still calls OpenAI."""
    breakers = UserBreakers(1, timedelta(minutes=10), daily_max_calls=1)
    middleware = WhitelistMiddleware({OWNER, STRANGER})
    seen = {}

    async def handler(event, data):
        seen[data["event_from_user"].id] = data[name]
        data[name].check(datetime.now(UTC))  # the handler's one OpenAI call

    for user_id in (OWNER, STRANGER):
        update, _ = make_update()
        data = {
            "event_from_user": SimpleNamespace(id=user_id),
            "session_factory": session_factory,
            registry: breakers,
        }
        await middleware(handler, update, data)

    assert seen[OWNER] is breakers.for_user(OWNER)
    assert seen[STRANGER] is breakers.for_user(STRANGER)
    with pytest.raises(BudgetExceededError):
        seen[OWNER].check(datetime.now(UTC))


async def test_a_blocked_stranger_gets_no_breaker(session_factory):
    breakers = UserBreakers(1, timedelta(minutes=10))
    update, _ = make_update()
    data = {
        "event_from_user": SimpleNamespace(id=99),
        "session_factory": session_factory,
        "breakers": breakers,
    }
    await WhitelistMiddleware({OWNER})(lambda e, d: None, update, data)
    assert "breaker" not in data
    assert breakers._by_user == {}


# --- the reader -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("limit", "reason"), [("reader_breaker_max_calls", "rate"), ("reader_daily_max_calls", "daily")]
)
async def test_one_users_spent_reader_limit_leaves_the_other_reading(
    session_factory,
    chapters,  # noqa: F811
    tmp_path,
    caplog,
    limit,
    reason,
):
    caplog.set_level("INFO", logger="kielikaveri")
    fake = lookup_openai()
    app = build_app(
        session_factory, tmp_path, client=fake, whitelist=f"{OWNER},{STRANGER}", **{limit: 1}
    )
    spend(app[READER_BREAKERS].for_user(STRANGER))
    async with TestClient(TestServer(app)) as client:
        theirs = await client.post(
            "/api/lookup", json=word_body(chapters.theirs), headers=header(user_id=STRANGER)
        )
        assert (theirs.status, await theirs.json()) == (503, {"reason": reason})
        assert fake.requests == []

        mine = await client.post("/api/lookup", json=word_body(chapters.done), headers=header())
        assert mine.status == 200
        assert (await mine.json())["lemma"] == "talo"
    assert len(fake.requests) == 1
    assert any(f"event=reader.lookup user_id={OWNER} " in r.getMessage() for r in caplog.records)


# --- the translator -------------------------------------------------------------------------


async def test_one_users_spent_day_fails_their_chapter_and_translates_the_others(
    session_factory, caplog
):
    """The queue: A's chapter first, A's day already spent. A's chapter
    fails with "try tomorrow" without a call, B's is translated after it."""
    caplog.set_level("INFO", logger="kielikaveri")
    mine = await _stored(session_factory)
    theirs = await _stored(session_factory, user_id=STRANGER, text=OTHER_BOOK_TEXT)
    for book_id in (mine, theirs):
        async with session_factory() as session:
            await queue_chapter(session, (await _chapter(session_factory, book_id, 1)).id)
            await session.commit()
    translator, client, notify = make_translator(session_factory, *OTHER)
    translator._breakers = UserBreakers(100, timedelta(minutes=10), daily_max_calls=len(FIRST))
    spend(translator._breakers.for_user(OWNER), len(FIRST))

    task = asyncio.create_task(translator.run())
    try:
        await _wait_for(lambda: notify.await_count == 2)
    finally:
        await _stop(task)

    events = {c.args[0].user_id: c.args[0] for c in notify.await_args_list}
    assert events[OWNER].status is ChapterStatus.failed
    assert events[OWNER].error.startswith("BudgetExceededError:")
    assert events[STRANGER].status is ChapterStatus.done
    assert client.responses.create.await_count == len(OTHER)
    assert (await _chapter(session_factory, theirs, 1)).status is ChapterStatus.done
    # Whose chapter and whose tokens: on the chapter's lines and every call's.
    lines = [r.getMessage() for r in caplog.records]
    assert any(
        f"event=translate.chapter_end book_id={theirs} user_id={STRANGER}" in m for m in lines
    )
    calls = [m for m in lines if m.startswith("event=llm.response")]
    assert len(calls) == len(OTHER)
    assert all(m.startswith(f"event=llm.response user_id={STRANGER} ") for m in calls)


async def test_a_restart_seeds_each_users_day_apart(session_factory):
    """Calls of the last 24 hours count against the owner of the book they
    were for, not against everyone's."""
    from test_translator_hardening import _finished

    mine = await _stored(session_factory)
    theirs = await _stored(session_factory, user_id=STRANGER, text=OTHER_BOOK_TEXT)
    now = datetime.now(UTC)
    await _finished(session_factory, mine, 1, 3, now - timedelta(hours=1))
    await _finished(session_factory, theirs, 1, 1, now - timedelta(hours=1))
    translator, _, _ = make_translator(session_factory)
    translator._breakers = UserBreakers(100, timedelta(minutes=10), daily_max_calls=3)
    a, b = translator._breakers.for_user(OWNER), translator._breakers.for_user(STRANGER)

    task = asyncio.create_task(translator.run())
    try:
        await _wait_for(lambda: len(a._day_calls) == 3 and len(b._day_calls) == 1)
    finally:
        await _stop(task)

    with pytest.raises(BudgetExceededError):
        a.check(datetime.now(UTC))
    b.check(datetime.now(UTC))
    b.check(datetime.now(UTC))
