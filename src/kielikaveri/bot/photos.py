"""Photos of Finnish text sent to the bot (plan
2026-11-20-kirjakaveri-reader, "П11", Т3). Reading and storing is ocr.py;
this is the chat.

- A photo (its largest size), an image sent as a file (JPEG, PNG, WEBP -
  better quality) or an album: one text in "📥 Входящие". An album comes
  as separate messages with one media_group_id: they are gathered in
  memory, per user, until ALBUM_PAUSE passes with no new page, and read in
  the order they were sent. Single photos one after another are separate
  texts ("это продолжение" joins them, Т4).
- While the pages are read, one message says "Распознаю 2/3…"; then it
  goes and the answer comes: "📄 Сохранила «…» во Входящие", "📖 Открыть"
  and "✍️ Проверить распознанное" (the reader's edit screen). A poor page
  or many words the FST does not know add "много неуверенных мест".
- A Russian caption (on any photo of the album) is an instruction about
  this text, as a .txt's caption is (bot/instructions.handle_instruction).
  Any other caption is ignored.
- A file over ocr_max_image_bytes is refused before it is downloaded (by
  Telegram's file_size). The router stands before bot/books.py's, which
  takes every other document (a .txt among them).

The images live in memory for the call only; the log carries counts and
outcomes, never the text, the caption or a file id - the path runs with the
reader's RedactBookText on, as bot/texts.py's does.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, Message, WebAppInfo
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kielikaveri import ocr, texts_core
from kielikaveri.bot.handlers import with_query_param
from kielikaveri.bot.instructions import handle_instruction
from kielikaveri.bot.texts import (
    BREAKER_TEXT,
    DUPLICATE_TEXT,
    SAVED_TEXT,
    TOO_LONG_TEXT,
)
from kielikaveri.config import Settings
from kielikaveri.lang_detect import has_cyrillic
from kielikaveri.llm.breaker import BudgetExceededError, CallBreaker, CircuitOpenError
from kielikaveri.llm.client import make_client
from kielikaveri.reader.lookup import _book_text_in_flight

logger = logging.getLogger(__name__)

router = Router(name="photos")

# The pages of an album arrive within a second or so of each other.
ALBUM_PAUSE = 1.5
IMAGE_TYPES = ("image/jpeg", "image/png", "image/webp")
IMAGE_EXTENSIONS = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

OPEN_BUTTON = "📖 Открыть"
CHECK_BUTTON = "✍️ Проверить распознанное"
PROGRESS_TEXT = "Распознаю {number}/{total}…"
UNCERTAIN_TEXT = "Много неуверенных мест - проверь распознанное."
NO_OPENAI_TEXT = "Распознать не могу - не настроен OpenAI."
DAILY_CAP_TEXT = "Дневной предел распознавания ({limit} страниц) исчерпан, пришли завтра."
DAILY_LEFT_TEXT = (
    "Дневной предел распознавания - {limit} страниц, на сегодня осталось {left}. "
    "Пришли меньше страниц или завтра."
)
TOO_BIG_TEXT = "Картинка слишком большая: беру до {limit} МБ."
TOO_MANY_TEXT = "Страниц слишком много: беру до {limit} за раз."
FORMAT_TEXT = "Такую картинку не прочитаю: пришли фото или файл JPEG, PNG, WEBP."
NOT_FINNISH_TEXT = "{where}не финский текст - ничего не сохранила. Распознаю только финский."
UNREADABLE_TEXT = "{where}не смогла прочитать текст - ничего не сохранила. Пришли фото почётче."
FAILED_TEXT = "Не получилось распознать {where}- ничего не сохранила. Пришли ещё раз."


# --- what an update carries ----------------------------------------------------------


def _image_type(message: Message) -> str | None:
    """The image's MIME type the model takes, None if it takes no such."""
    if message.photo:
        return "image/jpeg"
    document = message.document
    if document.mime_type in IMAGE_TYPES:
        return document.mime_type
    name = (document.file_name or "").lower()
    return next((t for ext, t in IMAGE_EXTENSIONS.items() if name.endswith(ext)), None)


def _is_image_document(message: Message) -> bool:
    document = message.document
    if document is None:
        return False
    return _image_type(message) is not None or (document.mime_type or "").startswith("image/")


def _file(message: Message):
    """The PhotoSize or Document to download: a photo's largest size."""
    if message.photo:
        return max(message.photo, key=lambda size: size.width * size.height)
    return message.document


# --- an album ------------------------------------------------------------------------


@dataclass
class _Album:
    messages: list[Message] = field(default_factory=list)
    last: float = 0.0


_ALBUMS: dict[tuple[int, str], _Album] = {}


async def _gathered(message: Message) -> list[Message] | None:
    """The album's messages once ALBUM_PAUSE passed with no new page - to
    the update of its first page; None to the others (already counted)."""
    if message.media_group_id is None:
        return [message]
    key = (message.from_user.id, message.media_group_id)
    album = _ALBUMS.get(key)
    if album is not None:
        album.messages.append(message)
        album.last = time.monotonic()
        return None
    album = _ALBUMS[key] = _Album([message], time.monotonic())
    try:
        while (wait := album.last + ALBUM_PAUSE - time.monotonic()) > 0:
            await asyncio.sleep(wait)
    finally:
        del _ALBUMS[key]
    return sorted(album.messages, key=lambda m: m.message_id)


# --- the handler ---------------------------------------------------------------------


@router.message(F.photo)
@router.message(F.func(_is_image_document))
async def photo_message(
    message: Message,
    bot: Bot,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    breaker: CallBreaker,
    ocr_breaker: CallBreaker,
) -> None:
    messages = await _gathered(message)
    if messages is None:
        return
    first = messages[0]
    refusal = _refusal(messages, settings)
    if refusal is not None:
        logger.info("event=photos.refused pages=%d reason=%s", len(messages), refusal[0])
        await first.answer(refusal[1])
        return
    text_id = await _read(first, messages, bot, session_factory, settings, breaker, ocr_breaker)
    caption = next((c for m in messages if (c := (m.caption or "").strip())), "")
    if text_id is not None and has_cyrillic(caption):
        await handle_instruction(first, session_factory, settings, breaker, caption, text_id)


def _refusal(messages: list[Message], settings: Settings) -> tuple[str, str] | None:
    """(reason, answer) for pages refused before anything is downloaded."""
    if any(_image_type(m) is None for m in messages):
        return "format", FORMAT_TEXT
    limit = settings.ocr_max_image_bytes
    # Telegram's file_size: a big file is never downloaded.
    if any((_file(m).file_size or 0) > limit for m in messages):
        return "too_big", TOO_BIG_TEXT.format(limit=limit // 1_000_000)
    if len(messages) > ocr.MAX_PAGES:
        return "too_many", TOO_MANY_TEXT.format(limit=ocr.MAX_PAGES)
    if not settings.openai_api_key:
        return "no_openai", NO_OPENAI_TEXT
    return None


async def _read(
    first: Message,
    messages: list[Message],
    bot: Bot,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    breaker: CallBreaker,
    ocr_breaker: CallBreaker,
) -> str | None:
    """The pages read and stored, answered: the text's id, None if not."""
    total = len(messages)
    progress = await first.answer(PROGRESS_TEXT.format(number=1, total=total))

    async def on_page(number: int, _total: int) -> None:
        if number > 1:
            with contextlib.suppress(TelegramAPIError):
                await bot.edit_message_text(
                    PROGRESS_TEXT.format(number=number, total=total),
                    chat_id=progress.chat.id,
                    message_id=progress.message_id,
                )

    # No SDK retries: ocr.py retries once itself, under its breaker.
    client = make_client(settings.openai_api_key, settings.ocr_timeout_seconds, max_retries=0)
    title_client = make_client(settings.openai_api_key, settings.openai_timeout_seconds)
    flag = _book_text_in_flight.set(True)
    try:
        images = []
        for message in messages:
            downloaded = await bot.download(_file(message))
            images.append(ocr.Image(downloaded.getvalue(), _image_type(message)))
        saved = await ocr.photo_text(
            session_factory,
            client,
            ocr_breaker,
            settings.openai_ocr_model or settings.openai_text_model,
            first.from_user.id,
            images,
            make_title=texts_core.title_maker(title_client, breaker, settings.openai_text_model),
            on_page=on_page,
        )
    except Exception as error:
        # _failure answers the expected ones; anything else is a bug.
        reply = _failure(error, settings, ocr_breaker, total)
        if reply is None:
            raise
        await _drop(bot, progress)
        await first.answer(reply)
        return None
    finally:
        _book_text_in_flight.reset(flag)
    await _drop(bot, progress)
    title = saved.text["title"]
    reply = (DUPLICATE_TEXT if saved.duplicate else SAVED_TEXT).format(title=title)
    if saved.uncertain and not saved.duplicate:
        reply += f"\n{UNCERTAIN_TEXT}"
    await first.answer(reply, reply_markup=_text_markup(settings, saved.text["id"]))
    return saved.text["id"]


def _where(page: int, total: int) -> str:
    return "На фото " if total == 1 else f"На странице {page} "


def _failure(error: Exception, settings: Settings, ocr_breaker: CallBreaker, total: int):
    """The answer to a failure, None for one that is a bug."""
    if isinstance(error, BudgetExceededError):
        left = ocr_breaker.daily_left(datetime.now(UTC))
        limit = settings.ocr_daily_max_pages
        if left:
            return DAILY_LEFT_TEXT.format(limit=limit, left=left)
        return DAILY_CAP_TEXT.format(limit=limit)
    if isinstance(error, CircuitOpenError):
        return BREAKER_TEXT
    if isinstance(error, ocr.NotFinnishError):
        where = _where(error.page, total)
        text = UNREADABLE_TEXT if error.reason == ocr.UNREADABLE else NOT_FINNISH_TEXT
        return text.format(where=where)
    if isinstance(error, ocr.PageFailedError):
        return FAILED_TEXT.format(where="фото " if total == 1 else f"страницу {error.page} ")
    if isinstance(error, texts_core.BadInputError):
        return TOO_LONG_TEXT.format(limit=f"{texts_core.MAX_TEXT_CHARS:,}".replace(",", " "))
    if isinstance(error, TelegramAPIError):
        # The download: nothing was read yet.
        logger.warning("event=photos.download_failed error=%s", type(error).__name__)
        return FAILED_TEXT.format(where="фото " if total == 1 else "альбом ")
    return None


async def _drop(bot: Bot, progress: Message) -> None:
    with contextlib.suppress(TelegramAPIError):
        await bot.delete_message(progress.chat.id, progress.message_id)


def _text_markup(settings: Settings, text_id: str) -> InlineKeyboardMarkup | None:
    if not settings.reader_url:
        return None

    def button(label: str, screen: str) -> InlineKeyboardButton:
        url = with_query_param(settings.reader_url, "screen", screen)
        return InlineKeyboardButton(
            text=label, web_app=WebAppInfo(url=with_query_param(url, "id", text_id))
        )

    return InlineKeyboardMarkup(
        inline_keyboard=[[button(OPEN_BUTTON, "text")], [button(CHECK_BUTTON, "text-edit")]]
    )
