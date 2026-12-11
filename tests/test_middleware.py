import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram.types import Chat, Message, Update
from conftest import log_fields

from kielikaveri.bot.middleware import (
    DECLINE_TEXT,
    RequestLoggingMiddleware,
    WhitelistMiddleware,
    _update_preview,
)
from kielikaveri.db.engine import create_all, make_engine, make_session_factory
from kielikaveri.logging_context import trace_id_var


@pytest.fixture
async def session_factory():
    # A whitelisted user's first update creates their `users` row.
    engine = make_engine("sqlite+aiosqlite://")
    await create_all(engine)
    yield make_session_factory(engine)
    await engine.dispose()


# Settings as the middleware reads them: user 1 is the owner.
OWNER_1 = SimpleNamespace(owner_user_id=1)


def make_update():
    message = SimpleNamespace(answer=AsyncMock())
    update = Update.model_construct(update_id=1, message=message)
    return update, message


def make_callback_update(data: str = "cb:1", *, inline: bool = False) -> Update:
    # Exactly one of message/inline_message_id is set on a real CallbackQuery
    # (aiogram.types.CallbackQuery docstring) - message for a button under a
    # message the bot sent normally, inline_message_id for one sent via
    # Telegram's inline mode (message=None in that case).
    if inline:
        callback_query = SimpleNamespace(
            data=data,
            message=None,
            inline_message_id="inline123",
            from_user=SimpleNamespace(id=1),
            answer=AsyncMock(),
        )
    else:
        callback_query = SimpleNamespace(
            data=data,
            message=SimpleNamespace(answer=AsyncMock()),
            inline_message_id=None,
            from_user=SimpleNamespace(id=1),
            answer=AsyncMock(),
        )
    return Update.model_construct(update_id=1, callback_query=callback_query)


async def test_whitelisted_user_reaches_handler(session_factory):
    middleware = WhitelistMiddleware({1, 2})
    update, message = make_update()
    handler = AsyncMock(return_value="handled")
    data = {"event_from_user": SimpleNamespace(id=1), "session_factory": session_factory}

    result = await middleware(handler, update, data)

    assert result == "handled"
    handler.assert_awaited_once_with(update, data)
    message.answer.assert_not_called()


def _declined_message():
    update, message = make_update()
    return update, message.answer, None


def _declined_callback():
    # A blocked callback_query must still get answered - otherwise Telegram
    # leaves the tapped button's loading spinner stuck until its own timeout.
    update = make_callback_update()
    return update, update.callback_query.answer, update.callback_query.message.answer


@pytest.mark.parametrize(
    "build", [_declined_message, _declined_callback], ids=["message", "callback"]
)
async def test_non_whitelisted_user_is_declined_without_calling_handler(build):
    middleware = WhitelistMiddleware({1})
    update, answer, silent = build()
    handler = AsyncMock()
    data = {"event_from_user": SimpleNamespace(id=999)}

    result = await middleware(handler, update, data)

    assert result is None
    handler.assert_not_awaited()
    answer.assert_awaited_once_with(DECLINE_TEXT)
    if silent is not None:
        silent.assert_not_called()


async def test_channel_post_passes_through():
    # A channel post is authored by the channel, not a Telegram user - there
    # is no from_user, and thus nothing to check against the whitelist.
    middleware = WhitelistMiddleware({1})
    chat = Chat(id=-100123, type="channel")
    post = Message.model_construct(message_id=1, date=0, chat=chat, from_user=None)
    update = Update.model_construct(update_id=1, channel_post=post)
    handler = AsyncMock(return_value="handled")

    result = await middleware(handler, update, {})

    assert result == "handled"
    handler.assert_awaited_once_with(update, {})


async def test_message_with_no_resolvable_user_is_blocked():
    # A channel post auto-forwarded into its linked discussion group: Telegram
    # sets message.from_user to None and message.sender_chat to the channel,
    # so aiogram's UserContextMiddleware never sets event_from_user - but this
    # is still a real, handleable message, not a channel_post update. Must be
    # blocked like any other unverifiable sender, not waved through.
    # (Not the same as an anonymous group admin: those carry a real from_user
    # - the GroupAnonymousBot pseudo-user - and are blocked by the ordinary
    # not-in-whitelist branch instead, exercised by the test above.)
    middleware = WhitelistMiddleware({1})
    group = Chat(id=-100456, type="supergroup")
    message = SimpleNamespace(
        chat=group, sender_chat=Chat(id=-100789, type="channel"), answer=AsyncMock()
    )
    update = Update.model_construct(update_id=1, message=message)
    handler = AsyncMock(return_value="handled")

    result = await middleware(handler, update, {})

    assert result is None
    handler.assert_not_awaited()
    message.answer.assert_not_called()


async def _succeeds(event, data):
    return "handled"


async def _blocked(event, data):
    data["_route_blocked"] = True


async def _fails(event, data):
    raise ValueError("boom")


@pytest.mark.parametrize(
    "handler, status",
    [(_succeeds, "success"), (_blocked, "blocked"), (_fails, "error")],
)
async def test_request_logging_logs_received_and_completed_with_its_status(handler, status, caplog):
    middleware = RequestLoggingMiddleware()
    update, _message = make_update()
    # The owner's: an error goes on as it is (anyone else's - test_privacy).
    data = {"event_from_user": SimpleNamespace(id=1), "settings": OWNER_1}

    with caplog.at_level(logging.INFO, logger="kielikaveri.bot.middleware"):
        if status == "error":
            with pytest.raises(ValueError):  # re-raised, not swallowed
                await middleware(handler, update, data)
        else:
            await middleware(handler, update, data)

    events = [log_fields(r.message) for r in caplog.records]
    received = next(f for f in events if f.get("event") == "update_received")
    assert (received["user_id"], received["kind"]) == ("1", "message")
    completed = next(f for f in events if f.get("event") == "request_completed")
    assert completed["status"] == status
    assert int(completed["duration_ms"]) >= 0


async def test_request_logging_marks_cancelled_status_and_reraises_on_task_cancel(caplog):
    """asyncio.CancelledError is a BaseException, not an Exception, since
    Python 3.8 - a plain `except Exception` around the handler call would
    miss it entirely, and `finally` would still log request_completed but
    with the misleading status=success for a request that was actually
    cancelled mid-flight (e.g. polling shutdown). Reproduces a genuine task
    cancellation, not a raised exception - `middleware(...)` must run as a
    real asyncio.Task for cancel() to deliver CancelledError the way it
    would for a real in-flight update."""
    middleware = RequestLoggingMiddleware()
    update, _message = make_update()
    started = asyncio.Event()

    async def hanging_handler(event, data):
        started.set()
        await asyncio.sleep(10)

    with caplog.at_level(logging.INFO, logger="kielikaveri.bot.middleware"):
        task = asyncio.create_task(middleware(hanging_handler, update, {}))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    completed = next(
        log_fields(r.message)
        for r in caplog.records
        if log_fields(r.message).get("event") == "request_completed"
    )
    assert completed["status"] == "cancelled"


async def test_request_logging_wraps_whitelist_and_shares_trace_id(caplog, session_factory):
    """One flow through RequestLoggingMiddleware -> WhitelistMiddleware -> handler
    must leave every log entry tagged with the same trace_id (the actual
    correlation guarantee the whole scheme depends on)."""
    outer = RequestLoggingMiddleware()
    inner = WhitelistMiddleware({1})
    update, _message = make_update()
    handler = AsyncMock(return_value="handled")
    data = {"event_from_user": SimpleNamespace(id=1), "session_factory": session_factory}

    async def dispatch(event, data):
        return await inner(handler, event, data)

    with caplog.at_level(logging.DEBUG):
        await outer(dispatch, update, data)

    # aiosqlite logs from its own worker thread, outside the update's
    # context - and is kept above DEBUG in a real run (logging_config.py).
    trace_ids = {
        r.trace_id for r in caplog.records if hasattr(r, "trace_id") and r.name != "aiosqlite"
    }
    assert len(trace_ids) == 1
    handler.assert_awaited_once()


# --- _update_preview: logged user content can't break the log format --------


def test_update_preview_escapes_embedded_newlines_and_control_chars():
    # A user message containing what looks like a second log line, or a raw
    # ANSI escape, must stay inside this one repr()'d string - not become a
    # literal newline (or terminal control code) once written to the log.
    payload = "hi\ntrace=fake0000 event=request_completed status=success\nERROR fake injected line"
    update = Update.model_construct(
        update_id=1, message=SimpleNamespace(text=payload, from_user=SimpleNamespace(id=1))
    )

    preview = _update_preview(update)

    assert "\n" not in preview
    assert preview == f"text={payload!r}"


@pytest.mark.parametrize(
    "fields, preview",
    [
        ({"message": SimpleNamespace(text="a" * 5000)}, f"text={'a' * 200!r}"),
        ({"callback_query": SimpleNamespace(data="d" * 5000)}, f"callback_data={'d' * 200!r}"),
    ],
    ids=["message_text", "callback_data"],
)
def test_update_preview_truncates_long_user_content(fields, preview):
    for value in fields.values():
        value.from_user = SimpleNamespace(id=1)
    update = Update.model_construct(update_id=1, **fields)

    assert _update_preview(update) == preview


# --- trace_id isolation under real asyncio concurrency -----------------------


async def test_concurrent_updates_never_leak_trace_id_across_tasks(caplog):
    """The actual correlation guarantee: two Updates processed concurrently
    (as aiogram genuinely does - one asyncio Task per Update, each carrying
    its own copy of the context) must never let one request's trace_id bleed
    into the other's, no matter how their awaits interleave.

    Interleaving is forced deterministically via a strict ping-pong
    (A0, B0, A1, B1, A2, B2) using asyncio.Event, not left to timing - this
    is the adversarial worst case (every single step interleaved), not a
    probable-but-unproven one relying on sleep() durations.
    """
    middleware = RequestLoggingMiddleware()
    checkpoint_logger = logging.getLogger("kielikaveri.bot.middleware")
    turn_a, turn_b = asyncio.Event(), asyncio.Event()
    turn_a.set()
    observed: list[tuple[str, str]] = []  # (label, trace_id_var.get() at that instant)

    async def run(label: str, mine: asyncio.Event, other: asyncio.Event) -> None:
        for step in range(3):
            await mine.wait()
            mine.clear()
            observed.append((label, trace_id_var.get()))
            checkpoint_logger.debug("checkpoint request=%s step=%d", label, step)
            other.set()

    update_a, _ = make_update()
    update_b, _ = make_update()

    with caplog.at_level(logging.DEBUG, logger="kielikaveri.bot.middleware"):
        await asyncio.gather(
            middleware(lambda event, data: run("A", turn_a, turn_b), update_a, {}),
            middleware(lambda event, data: run("B", turn_b, turn_a), update_b, {}),
        )

    # Proves this genuinely interleaved step by step - not "A ran to
    # completion, then B ran", which would make the isolation check below
    # trivially true even with a broken (shared/global) trace_id.
    assert [label for label, _trace in observed] == ["A", "B", "A", "B", "A", "B"]

    trace_of_a = {trace for label, trace in observed if label == "A"}
    trace_of_b = {trace for label, trace in observed if label == "B"}
    assert len(trace_of_a) == 1  # every checkpoint inside A's task saw the same trace_id
    assert len(trace_of_b) == 1  # ... and every checkpoint inside B's task saw the same trace_id
    assert (
        trace_of_a != trace_of_b
    )  # ... and never each other's - the actual leak this guards against
    assert "-" not in (trace_of_a | trace_of_b)  # both were assigned, not left at the unset default

    # Same guarantee end-to-end through the real logging pipeline, not just
    # the raw contextvar: every emitted LogRecord carries its own request's
    # trace_id, never the concurrently-running one's.
    checkpoints = [r for r in caplog.records if r.getMessage().startswith("checkpoint request=")]
    assert len(checkpoints) == 6
    expected_trace = {"A": next(iter(trace_of_a)), "B": next(iter(trace_of_b))}
    for record in checkpoints:
        label = record.getMessage().split("request=")[1].split(" ")[0]
        assert record.trace_id == expected_trace[label]


# --- every update kind gets its own trace, not just plain messages ----------


@pytest.mark.parametrize(
    "build_update,expected_kind",
    [
        (lambda: make_update()[0], "message"),
        (lambda: make_callback_update(), "callback_query"),
        (lambda: make_callback_update(inline=True), "callback_query"),
        (
            lambda: Update.model_construct(
                update_id=1,
                channel_post=Message.model_construct(
                    message_id=1, date=0, chat=Chat(id=-100123, type="channel"), from_user=None
                ),
            ),
            "channel_post",
        ),
        (
            # poll_answer is a real Update field aiogram supports - just one
            # this bot wires up no handler for, so it must fall into the
            # generic bucket rather than crash _update_kind's if-chain.
            lambda: Update.model_construct(update_id=1, poll_answer=SimpleNamespace()),
            "other",
        ),
    ],
    ids=[
        "message",
        "callback_query",
        "inline_mode_callback_query",
        "channel_post",
        "unknown_update_type",
    ],
)
async def test_request_logging_starts_a_fresh_trace_for_every_update_kind(
    build_update, expected_kind, caplog
):
    middleware = RequestLoggingMiddleware()
    update = build_update()
    handler = AsyncMock(return_value="handled")

    assert trace_id_var.get() == "-"
    with caplog.at_level(logging.INFO, logger="kielikaveri.bot.middleware"):
        await middleware(handler, update, {})
    assert trace_id_var.get() == "-"  # reset after the request, not leaked to the next task

    handler.assert_awaited_once()
    received = next(
        log_fields(r.message)
        for r in caplog.records
        if log_fields(r.message).get("event") == "update_received"
    )
    assert received["kind"] == expected_kind

    trace_ids = {r.trace_id for r in caplog.records}
    assert trace_ids == {next(iter(trace_ids))}  # exactly one trace_id for this update
    assert next(iter(trace_ids)) != "-"  # and it was actually assigned


# --- callback_data survives the full middleware chain unchanged -------------


async def test_callback_data_reaches_the_handler_and_the_log_unchanged(caplog, session_factory):
    """The value the real handler acts on (event.callback_query.data) and
    the value logged at update_received.detail must be the exact same
    string - through RequestLoggingMiddleware AND WhitelistMiddleware,
    neither of which may read, mutate, or re-encode it along the way."""
    outer = RequestLoggingMiddleware()
    inner = WhitelistMiddleware({1})
    # Realistic shape: a short key and an index separated by colons, as
    # bot/texts.py's ➕ buttons pack them, plus a uuid4.
    payload = "chatadd:258c89c3f781:eee5797f-9875-4c52-9e01-78da1482b612"
    update = make_callback_update(data=payload)
    received_by_handler: dict[str, str] = {}

    async def real_handler(event, data):
        received_by_handler["data"] = event.callback_query.data
        return "handled"

    async def dispatch(event, data):
        return await inner(real_handler, event, data)

    # The owner's update: only theirs is previewed (Р1).
    request_data = {
        "event_from_user": SimpleNamespace(id=1),
        "session_factory": session_factory,
        "settings": OWNER_1,
    }
    with caplog.at_level(logging.DEBUG, logger="kielikaveri.bot.middleware"):
        result = await outer(dispatch, update, request_data)

    assert result == "handled"
    assert received_by_handler["data"] == payload

    detail = next(r.message for r in caplog.records if "event=update_received.detail" in r.message)
    assert f"callback_data={payload!r}" in detail
