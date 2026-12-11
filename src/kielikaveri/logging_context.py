"""Per-update trace id, threaded through logging via contextvars.

aiogram runs each incoming Update in its own asyncio task, so a ContextVar
set at the top of that task (bot/middleware.py's RequestLoggingMiddleware)
stays correct across every awaited call inside it - LLM requests, FST
lookups, DB writes - without passing trace_id through every function
signature along the way.

Injected via a LogRecordFactory, not a logging.Filter: a Filter only runs on
the handlers it's attached to, so anything that reads LogRecords a different
way (pytest's caplog fixture attaches its own capture handler and never sees
handler-level filters) would see records with no trace_id at all. A record
factory runs once at record creation, before any handler or filter, so
every record - ours, a library's, or one caplog captures in a test - carries
%(trace_id)s.
"""

from __future__ import annotations

import logging
import uuid
from contextvars import ContextVar

trace_id_var: ContextVar[str] = ContextVar("trace_id", default="-")

# Whose request this is (plan 2026-11-20-kirjakaveri-reader, Р1): set by
# the bot's RequestLoggingMiddleware, the reader's check_init_data and the
# translator per chapter, read by every line about OpenAI tokens - so the
# spend per user comes out of the journal with one grep. A task started
# inside a request (the reader's warm-up, the photo album's collector)
# inherits it with the rest of the context.
user_id_var: ContextVar[int | None] = ContextVar("user_id", default=None)


def new_trace_id() -> str:
    return uuid.uuid4().hex[:8]


_base_factory = logging.getLogRecordFactory()


def _trace_id_record_factory(*args: object, **kwargs: object) -> logging.LogRecord:
    record = _base_factory(*args, **kwargs)
    record.trace_id = trace_id_var.get()
    return record


# Installed once at import time (idempotent - re-installing the same factory
# is harmless) so it's active for every entry point that ever imports this
# module, tests included, regardless of whether setup_logging() has run yet.
logging.setLogRecordFactory(_trace_id_record_factory)


# --- an exception without its text ---------------------------------------------------

# Classes listed for an exception's __cause__/__context__ chain, at most.
_CHAIN_DEPTH = 10


class LoggedError(Exception):
    """Stands in for a logged exception: carries the real one's stack, but
    only the class names of it and its chain as the message."""


def _class_name(exc: BaseException) -> str:
    cls = type(exc)
    if cls.__module__ == "builtins":
        return cls.__qualname__
    return f"{cls.__module__}.{cls.__qualname__}"


def _chain_names(exc: BaseException) -> str:
    """ "KeyError <- ValueError": the exception, then what it was raised
    from (or while handling) - names only, never str() of any of them."""
    names: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(names) < _CHAIN_DEPTH:
        seen.add(id(current))
        names.append(_class_name(current))
        if current.__cause__ is not None:
            current = current.__cause__
        elif current.__suppress_context__:
            current = None
        else:
            current = current.__context__
    return " <- ".join(names)


def scrubbed(exc: BaseException) -> LoggedError:
    """A stand-in for `exc` to log or re-raise: the real traceback, but only
    the class names of it and its chain as the message - str() of the
    exception, its chain and its __notes__ can quote the user's text."""
    return LoggedError(_chain_names(exc)).with_traceback(exc.__traceback__)
