from __future__ import annotations

import asyncio
import logging
import time
import weakref
from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware
from aiogram.types import TelegramObject, Update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kielikaveri.db.models import User
from kielikaveri.logging_context import new_trace_id, scrubbed, trace_id_var, user_id_var

logger = logging.getLogger(__name__)

DECLINE_TEXT = "Этот бот приватный и отвечает только своему владельцу."

# Just a readable log preview, not a content limit.
_PREVIEW_CHARS = 200


def _update_kind(event: TelegramObject) -> str:
    if not isinstance(event, Update):
        return type(event).__name__
    if event.message is not None:
        return "message"
    if event.callback_query is not None:
        return "callback_query"
    if event.channel_post is not None:
        return "channel_post"
    if event.edited_channel_post is not None:
        return "edited_channel_post"
    return "other"


def is_owner(user_id: int | None, data: dict[str, Any]) -> bool:
    """Whether this user's text may reach the log (plan
    2026-11-20-kirjakaveri-reader, Р1): only OWNER_USER_ID's - for anyone
    else only events, ids and counts. Unset (0) - nobody's."""
    settings = data.get("settings")
    owner = getattr(settings, "owner_user_id", 0)
    return bool(owner) and user_id == owner


def _update_preview(event: TelegramObject) -> str:
    """DEBUG-only detail for update_received - the actual text/callback data
    a user sent. Kept out of the INFO-level event so a normal run never
    writes raw message content; see logging policy in logging_config.py's
    module docstring and CLAUDE-adjacent plan notes for the reasoning.
    """
    if not isinstance(event, Update):
        return ""
    if event.message is not None:
        text = (
            getattr(event.message, "text", None)
            or getattr(event.message, "caption", None)
            or "<no text/caption>"
        )[:_PREVIEW_CHARS]
        return f"text={text!r}"
    if event.callback_query is not None:
        # callback_data is a bot-defined button payload, not free user text -
        # Telegram itself caps it at 64 bytes. Sliced anyway so this log line's safety doesn't depend on
        # trusting that platform limit rather than our own code.
        data = getattr(event.callback_query, "data", None)
        if data is not None:
            data = data[:_PREVIEW_CHARS]
        return f"callback_data={data!r}"
    return ""


# The two senderless update kinds this bot currently acts on - a channel
# post is authored by the channel, not by an individual Telegram user, so
# there is no `event_from_user` to check and nothing to block.
#
# NOT exhaustive: aiogram's UserContextMiddleware also resolves no user for
# message_reaction_count, non-premium chat_boost, removed_chat_boost and
# deleted_business_messages - they just never reach here today because no
# router handles them, so aiogram doesn't request them via allowed_updates.
# Wiring up a handler for any of those must add it to this tuple too, or
# every such update is silently dropped (return None below, no error).
#
# Everything else that resolves to no user (e.g. a channel post
# auto-forwarded into its linked discussion group, where `message.from_user`
# is None and `message.sender_chat` is the channel) must NOT pass through:
# it still carries a handleable payload, just from a sender we can't verify
# against the whitelist, so the safe default is to block it like any other
# stranger. This is different from an anonymous group admin, whose messages
# carry a real `from_user` (the `GroupAnonymousBot` pseudo-user) and are
# blocked by the ordinary not-in-whitelist branch above instead.
_NO_SENDER_UPDATE_FIELDS = ("channel_post", "edited_channel_post")

# Per-user limits (plan 2026-11-20-kirjakaveri-reader, Р1): the dispatcher's
# data holds a UserBreakers per kind (bot/main.py), a handler takes the
# sender's own breaker under the old name. Without a registry in the data
# (tests pass a plain breaker), nothing is replaced.
_USER_BREAKERS = {"breakers": "breaker", "ocr_breakers": "ocr_breaker"}


def _use_user_breakers(data: dict[str, Any], user_id: int) -> None:
    for registry, name in _USER_BREAKERS.items():
        breakers = data.get(registry)
        if breakers is not None:
            data[name] = breakers.for_user(user_id)


class RequestLoggingMiddleware(BaseMiddleware):
    """Registered first among outer middlewares (before WhitelistMiddleware) -
    assigns one trace_id per Update and logs the update_received /
    request_completed boundary around everything below it: whitelist check,
    routing, and the handler itself.

    Must run outermost so a blocked or errored update still gets a
    request_completed line - WhitelistMiddleware marks data["_route_blocked"]
    instead of raising, since aiogram gives no other way for an inner
    middleware to report its outcome back up the chain.
    """

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        token = trace_id_var.set(new_trace_id())
        start = time.monotonic()
        user = data.get("event_from_user")
        user_token = user_id_var.set(user.id if user else None)
        kind = _update_kind(event)
        logger.info("event=update_received user_id=%s kind=%s", user.id if user else None, kind)
        owner = is_owner(user.id if user else None, data)
        # The owner's only: another user's message is never quoted (Р1).
        preview = _update_preview(event) if owner else ""
        if preview:
            logger.debug("event=update_received.detail %s", preview)

        status = "success"
        try:
            result = await handler(event, data)
            if data.get("_route_blocked"):
                status = "blocked"
            return result
        except asyncio.CancelledError:
            # CancelledError is a BaseException (not Exception) since Python
            # 3.8 specifically so broad `except Exception` doesn't swallow
            # it - which also means it falls through to `finally` below
            # untouched unless caught here first. Without this branch, a
            # task cancelled mid-handler (e.g. polling shutdown) still logs
            # request_completed via `finally`, but with the wrong status:
            # status=success for a request that never actually finished.
            status = "cancelled"
            raise
        except Exception as exc:
            status = "error"
            if owner:
                logger.exception("event=request_completed.error")
                raise
            # Anyone else's: the stack, but not str() of the error or its
            # chain - it can quote their text. Raised on in its place, so
            # aiogram's own "Cause exception" line can't quote it either.
            stand_in = scrubbed(exc)
            logger.error(
                "event=request_completed.error error=%s", type(exc).__name__, exc_info=stand_in
            )
            raise stand_in from None
        finally:
            duration_ms = int((time.monotonic() - start) * 1000)
            logger.info("event=request_completed status=%s duration_ms=%d", status, duration_ms)
            user_id_var.reset(user_token)
            trace_id_var.reset(token)


class WhitelistMiddleware(BaseMiddleware):
    """Registered on dp.update.outer_middleware, after RequestLoggingMiddleware -
    runs before routing.

    Must be registered after the Dispatcher's own UserContextMiddleware
    (i.e. via `dp.update.outer_middleware(...)`, not passed to the
    Dispatcher constructor) so `event_from_user` is already resolved for
    every update type by the time this runs.

    Also creates the whitelisted user's `users` row on their first update,
    which is why it needs `session_factory` in the dispatcher's data
    (dp.start_polling(..., session_factory=...)), and hands the handler the
    user's own breakers (_use_user_breakers).
    """

    def __init__(self, whitelist: set[int]) -> None:
        self._whitelist = whitelist
        # User ids whose `users` row is known to exist, per database (one
        # session factory per engine; tests make a fresh one per test).
        # Saves a write transaction on every update after the first.
        self._known_users: weakref.WeakKeyDictionary[async_sessionmaker[AsyncSession], set[int]] = (
            weakref.WeakKeyDictionary()
        )

    async def _ensure_user_row(
        self, session_factory: async_sessionmaker[AsyncSession], user_id: int
    ) -> None:
        """Creates the `users` row every user_id column references -
        PRAGMA foreign_keys is on (db/engine.py), so no deck, note, card or
        book can be saved for a user without one. INSERT OR IGNORE: a second
        process, a concurrent update or an import_cards.py run may have
        created it already."""
        known = self._known_users.setdefault(session_factory, set())
        if user_id in known:
            return
        async with session_factory() as session:
            await session.execute(
                sqlite_insert(User)
                .values(id=user_id)
                .on_conflict_do_nothing(index_elements=[User.id])
            )
            await session.commit()
        # Only after the commit: a failed insert is retried on the next update.
        known.add(user_id)

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user = data.get("event_from_user")

        if user is not None:
            if user.id in self._whitelist:
                # Strictly after the whitelist check: a stranger gets no row.
                await self._ensure_user_row(data["session_factory"], user.id)
                _use_user_breakers(data, user.id)
                return await handler(event, data)
            logger.warning("event=route.blocked reason=whitelist user_id=%s", user.id)
            data["_route_blocked"] = True
            if isinstance(event, Update):
                if event.message is not None:
                    await event.message.answer(DECLINE_TEXT)
                elif event.callback_query is not None:
                    # Telegram shows a spinning loader on the tapped button
                    # until answerCallbackQuery is called - without this, a
                    # blocked callback_query leaves it stuck spinning until
                    # Telegram's own client-side timeout.
                    await event.callback_query.answer(DECLINE_TEXT)
            return None

        if isinstance(event, Update) and any(
            getattr(event, field, None) is not None for field in _NO_SENDER_UPDATE_FIELDS
        ):
            return await handler(event, data)
        logger.warning("event=route.blocked reason=no_sender")
        data["_route_blocked"] = True
        return None
