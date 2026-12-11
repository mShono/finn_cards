from __future__ import annotations

import asyncio
import contextlib
import functools
from datetime import timedelta

from aiogram import Bot, Dispatcher
from aiogram.types import BotCommand, MenuButtonCommands
from aiohttp import web

from kielikaveri.bot.books import router as books_router
from kielikaveri.bot.books import send_chapter_event
from kielikaveri.bot.handlers import router
from kielikaveri.bot.instructions import router as instructions_router
from kielikaveri.bot.middleware import RequestLoggingMiddleware, WhitelistMiddleware
from kielikaveri.bot.photos import router as photos_router
from kielikaveri.bot.texts import router as texts_router
from kielikaveri.config import Settings, load_settings
from kielikaveri.db.engine import make_engine, make_session_factory
from kielikaveri.llm.breaker import UserBreakers
from kielikaveri.llm.client import make_client
from kielikaveri.logging_config import setup_logging
from kielikaveri.reader.app import make_app
from kielikaveri.reader.lookup import install_log_redaction
from kielikaveri.translate.worker import Translator

# Shown behind Telegram's "/" menu button (plan 2026-11-20-kirjakaveri-reader,
# П8/8.1, П11): only the app and /help - a plain message is taken by
# bot/texts.py and bot/instructions.py. /app opens the Mini App - texts,
# learning, decks (bot/handlers.py's app_entry). /read, /learn, /decks and
# /delete are out of the menu, but typed by hand they still answer with a
# button to their own screen (read, learn_entry, decks_entry, delete_entry).
BOT_COMMANDS = [
    BotCommand(command="app", description="📱 Приложение: тексты, учёба, колоды"),
    BotCommand(command="help", description="Справка"),
]


async def set_up_menu(bot: Bot) -> None:
    """The commands list and the menu button that shows it."""
    await bot.set_my_commands(BOT_COMMANDS)
    # Always the commands button: a Mini App button here would replace the
    # command list. The reader opens from /app's inline button instead. Set
    # explicitly, so a WebApp button left by an older deploy is undone.
    await bot.set_chat_menu_button(menu_button=MenuButtonCommands())


def build_dispatcher(whitelist: set[int]) -> Dispatcher:
    """Middlewares and routers, in order. Separate from run() so routing
    tests go through exactly this, not a hand-copied router list.

    Callable once per process - aiogram refuses to attach a router twice.
    """
    dp = Dispatcher()
    # The user's text never reaches the log: bot/texts.py runs the shared
    # ingest/morphology/cards_save code with the reader's redaction on, and
    # the filter must be in place even before make_app installs it.
    install_log_redaction()
    # Registered after construction, so both run after the Dispatcher's own
    # UserContextMiddleware and can rely on event_from_user being set.
    # RequestLoggingMiddleware first - it must wrap WhitelistMiddleware to
    # log request_completed for updates the whitelist check blocks too.
    dp.update.outer_middleware(RequestLoggingMiddleware())
    dp.update.outer_middleware(WhitelistMiddleware(whitelist))
    # No learning, decks or edit routers: those live in the Mini App, the
    # bot only hands out their buttons (bot/handlers.py's learn_entry,
    # decks_entry, delete_entry). bot/decks.py and bot/edit.py are gone
    # (П6/К4); their old buttons are answered by the core router.
    dp.include_router(router)
    # Photos and images sent as files (П11, Т3) before books: the books
    # router takes every other document.
    dp.include_router(photos_router)
    dp.include_router(books_router)
    # Russian (any Cyrillic) is an instruction (П11, Т4), before the texts
    # router takes every other plain text: Finnish and English (Т2).
    dp.include_router(instructions_router)
    dp.include_router(texts_router)
    return dp


async def run(settings: Settings) -> None:
    if not settings.bot_token:
        raise RuntimeError("BOT_TOKEN is not set - see .env.example")
    if not settings.whitelist:
        # An empty whitelist doesn't fail open - WhitelistMiddleware blocks
        # everyone, owner included, with no error anywhere. Better to refuse
        # to start than to run a bot that silently ignores every message.
        raise RuntimeError("WHITELIST_USER_IDS is not set - see .env.example")

    bot = Bot(token=settings.bot_token)
    await set_up_menu(bot)
    dp = build_dispatcher(settings.whitelist)

    # Schema is managed by alembic (`alembic upgrade head`), not created here.
    engine = make_engine(settings.database_url)
    session_factory = make_session_factory(engine)

    # Breakers for the bot's whole lifetime (plan 3.8, point 3) - they must
    # not reset per handler call, or they could never trip. One per user
    # (Р1): WhitelistMiddleware hands a handler the sender's own as
    # `breaker` and `ocr_breaker`.
    breakers = UserBreakers(
        settings.breaker_max_calls, timedelta(minutes=settings.breaker_window_minutes)
    )

    # Photos of text (ocr.py): the bot's window, a daily cap in pages.
    ocr_breakers = UserBreakers(
        settings.breaker_max_calls,
        timedelta(minutes=settings.breaker_window_minutes),
        daily_max_calls=settings.ocr_daily_max_pages,
    )

    # Same process, own breaker (plan 2026-11-20-kirjakaveri-reader, "Старт П1").
    translator = Translator(
        session_factory,
        functools.partial(
            make_client,
            settings.openai_api_key,
            settings.translate_timeout_seconds,
            max_retries=settings.translate_max_retries,
        ),
        settings.openai_text_model,
        UserBreakers(
            settings.translate_breaker_max_calls,
            timedelta(minutes=settings.translate_breaker_window_minutes),
            daily_max_calls=settings.translate_daily_max_calls,
        ),
        functools.partial(send_chapter_event, bot),
    )
    # The reader (plan 2026-11-20-kirjakaveri-reader, "П2"). aiohttp's own
    # access log is off: reader/app.py logs each request without headers.
    reader = web.AppRunner(make_app(session_factory, settings, translator), access_log=None)
    await reader.setup()
    await web.TCPSite(reader, settings.reader_host, settings.reader_port).start()
    # Logs at once if the loop ever dies (plan 2026-11-20-kirjakaveri-reader, И1).
    translator_task = translator.start()

    try:
        await dp.start_polling(
            bot,
            session_factory=session_factory,
            settings=settings,
            breakers=breakers,
            ocr_breakers=ocr_breakers,
            translator=translator,
        )
    finally:
        # A chapter cut off here stays `translating` and is requeued on start.
        translator_task.cancel()
        # Exception too, so the cleanup below always runs; a death is already
        # logged with its traceback by the task's done-callback.
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await translator_task
        await reader.cleanup()
        await engine.dispose()
        await bot.session.close()


def main() -> None:
    settings = load_settings()
    # Without a handler, every logger.info() call across the app (token-usage
    # analytics, cache hits, ingest results) is silently dropped everywhere,
    # not just hidden from journalctl's caller - found live 27.08.2026 while
    # trying to read a log line that was never written. setup_logging wires
    # both a console handler (systemd/journald captures stdout) and a
    # rotated file, so history survives past journald's own retention.
    setup_logging(settings.log_level, settings.log_file)
    asyncio.run(run(settings))


if __name__ == "__main__":
    main()
