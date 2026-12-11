"""A book sent as a .txt, .epub, .fb2 or .fb2.zip document (plan
2026-11-20-kirjakaveri-reader, "П1"; EPUB and FB2 - "Ф1").

No upload button: the bot notices a book file, stores it split into chapters
and asks whether to translate it. "Да" queues chapter 1 for the background translator (translate/worker.py); later
chapters are queued by the reader as the previous one is opened. A failed
chapter comes back with a retry button.

A .txt splits by its heading lines (translate/chapters.py); an EPUB or
FB2 by its own markup, titled from its metadata (translate/ebook.py).
From there all formats go the same way. A file in Finnish is not a book
(П11, Т2): it becomes a text in "📥 Входящие" (bot/texts.save_text),
untranslated, with no size floor. The language is lang_detect.file_lang's.
A Russian caption is an instruction about the file (bot/instructions.py,
П11 Т4).

The book's text never goes to the log - ids, counts and the hash only.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path

from aiogram import Bot, F, Router
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kielikaveri.bot.instructions import handle_instruction
from kielikaveri.bot.texts import save_text
from kielikaveri.config import Settings
from kielikaveri.db.books import (
    chapter_by_number,
    delete_unstarted_book,
    find_book,
    queue_chapter,
    store_book,
    text_hash,
)
from kielikaveri.db.models import Book, BookChapter, ChapterStatus
from kielikaveri.lang_detect import FINNISH, file_lang, has_cyrillic
from kielikaveri.llm.breaker import CallBreaker
from kielikaveri.translate.chapters import (
    MAX_CHAPTERS,
    UndecodableError,
    decode_text,
    split_book,
)
from kielikaveri.translate.chapters import Book as SplitBook
from kielikaveri.translate.ebook import (
    TXT,
    DrmError,
    EbookError,
    TooLargeError,
    guess_format,
    parse_ebook,
)
from kielikaveri.translate.worker import ChapterEvent, Translator

logger = logging.getLogger(__name__)

router = Router(name="books")

NOT_TXT_TEXT = (
    "Книги принимаю в .txt, .epub, .fb2 и .fb2.zip. PDF, MOBI, DOCX и другие файлы пока не читаю."
)
BROKEN_BOOK_TEXT = (
    "Не смогла прочитать книгу: файл повреждён или это не EPUB/FB2. "
    "Пришли другой файл или книгу в .txt."
)
DRM_TEXT = "Книга защищена от копирования (DRM) - такую не прочитаю. Пришли файл без защиты."
TOO_LARGE_BOOK_TEXT = "Книга слишком большая: столько текста я не разберу. Пришли книгу покороче."
UNDECODABLE_TEXT = "Не смогла прочитать файл как текст. Пришли книгу в .txt (UTF-8 или cp1251)."
TOO_SHORT_TEXT = "В файле почти нет текста - это точно книга?"
TOO_MANY_CHAPTERS_TEXT = (
    "Нашла в файле глав - {count}, это слишком много: беру книги до {limit} глав. "
    "Похоже, в файле номера страниц на отдельных строках, и я приняла их за заголовки глав. "
    "Убери номера страниц и пришли книгу ещё раз."
)
# An EPUB's or FB2's chapters are its own markup: no page numbers to blame.
EBOOK_TOO_MANY_CHAPTERS_TEXT = (
    "В книге глав - {count}, это слишком много: беру книги до {limit} глав. "
    "Пришли книгу покороче или раздели её на тома."
)
# Without headings the book is cut into ~5000-char pieces - so many pieces
# means a very long text, not page numbers.
TOO_LONG_TEXT = (
    "Не нашла в файле заголовков глав, а без них книга делится на куски - "
    "их получилось {count}, это слишком много: беру книги до {limit} глав. "
    "Пришли книгу покороче или с заголовками глав."
)
# Shorter than this is a note, not a book - and not worth a glossary call.
MIN_BOOK_CHARS = 1000
# The translation prompts are written for Russian source text; English goes
# through the same ones and comes out worse. Said up front, not refused.
ENGLISH_NOTE = (
    "Книга на английском: пока перевожу её теми же подсказками, что и русские книги, "
    "поэтому перевод выйдет хуже."
)


@dataclass(frozen=True)
class _Parsed:
    text: str
    # None for a Finnish text: not split as a book.
    book: SplitBook | None
    source_hash: str
    source_lang: str
    format: str
    # An EPUB's or FB2's own title; None - the file name's.
    title: str | None = None


def _parse(raw: bytes, file_format: str) -> _Parsed:
    """Everything CPU-bound about an upload, run in one worker thread: a
    multi-megabyte book would otherwise stall the event loop (every other
    user's update) for the whole decode or unzip, the language (the FST)
    and the split."""
    if file_format == TXT:
        text = decode_text(raw)
        lang = file_lang(text)
        book = None if lang == FINNISH else split_book(text)
        return _Parsed(text, book, text_hash(text), lang, TXT)
    parsed = parse_ebook(raw)
    lang = file_lang(parsed.text)
    book = None if lang == FINNISH else parsed.book
    return _Parsed(parsed.text, book, text_hash(parsed.text), lang, parsed.format, parsed.title)


def _translate_question(source_lang: str) -> str:
    question = "Перевести на финский?"
    return f"{ENGLISH_NOTE}\n{question}" if source_lang == "en" else question


def _confirm_keyboard(book_id: str) -> InlineKeyboardMarkup:
    # "book:yes:" + a uuid4 = 45 bytes, under Telegram's 64-byte callback_data cap.
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="✅ Да, перевести", callback_data=f"book:yes:{book_id}"),
                InlineKeyboardButton(text="❌ Нет", callback_data=f"book:no:{book_id}"),
            ]
        ]
    )


def _retry_keyboard(chapter_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="🔁 Повторить", callback_data=f"book:retry:{chapter_id}")]
        ]
    )


_BOOK_SUFFIXES = {".zip", ".fb2", ".epub", ".txt"}


def _title(file_name: str | None) -> str:
    path = Path(file_name or "")
    # "Kirja.fb2.zip" -> "Kirja".
    while path.suffix.lower() in _BOOK_SUFFIXES:
        path = path.with_suffix("")
    stem = path.name.replace("_", " ").strip()
    return stem or "Книга"


def _ebook_refusal(error: EbookError) -> str:
    if isinstance(error, DrmError):
        return DRM_TEXT
    if isinstance(error, TooLargeError):
        return TOO_LARGE_BOOK_TEXT
    return BROKEN_BOOK_TEXT


def failure_reason(error: str | None) -> str:
    """worker._error_text puts the exception class first - what the user can do differs."""
    kind = (error or "").split(":", 1)[0]
    if kind == "RefusedError":
        return "модель отказалась переводить этот фрагмент"
    if kind == "MisalignedError":
        return "в переводе потерялись абзацы"
    # Before CircuitOpenError: a subclass, and the wait is a day, not minutes.
    if kind == "BudgetExceededError":
        return "дневной лимит переводов исчерпан, нажми 🔁 завтра"
    if kind == "CircuitOpenError":
        return "слишком много обращений к OpenAI подряд, сработал предохранитель"
    return "ошибка при переводе"


async def send_chapter_event(bot: Bot, event: ChapterEvent) -> None:
    """Translator's notify callback - the one place it reaches Telegram."""
    if event.status is ChapterStatus.done:
        await bot.send_message(
            event.user_id, f"📖 «{event.book_title}»: глава {event.number} переведена."
        )
        return
    await bot.send_message(
        event.user_id,
        f"Не получилось перевести главу {event.number} книги «{event.book_title}»: "
        f"{failure_reason(event.error)}.",
        reply_markup=_retry_keyboard(event.chapter_id),
    )


@router.message(F.document)
async def book_upload(
    message: Message,
    bot: Bot,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    breaker: CallBreaker,
) -> None:
    file_format = guess_format(message.document.file_name, message.document.mime_type)
    if file_format is None:
        await message.answer(NOT_TXT_TEXT)
        return
    stored = await _store_upload(message, bot, session_factory, settings, breaker, file_format)
    # A Russian caption is an instruction about this file ("положи в папку
    # YKI"); a refused file has nothing for it to act on.
    caption = (message.caption or "").strip()
    if stored is not None and has_cyrillic(caption):
        await handle_instruction(message, session_factory, settings, breaker, caption, stored)


async def _store_upload(
    message: Message,
    bot: Bot,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    breaker: CallBreaker,
    file_format: str,
) -> str | None:
    """The file stored as a text or a book and answered: its id (the one
    already stored for a duplicate), None if refused."""
    document = message.document
    # An EPUB carries its pictures: allowed up to what Telegram lets a bot
    # download; a .txt that big is not a book anyone reads.
    limit = settings.max_book_bytes if file_format == TXT else settings.max_ebook_bytes
    if document.file_size and document.file_size > limit:
        await message.answer(f"Файл слишком большой: больше {limit // 1_000_000} МБ.")
        return None

    downloaded = await bot.download(document)
    try:
        parsed = await asyncio.to_thread(_parse, downloaded.read(), file_format)
    except UndecodableError:
        await message.answer(UNDECODABLE_TEXT)
        return None
    except EbookError as error:
        logger.info("event=book.refused format=%s reason=%s", file_format, error.reason)
        await message.answer(_ebook_refusal(error))
        return None
    if parsed.book is None:
        logger.info("event=book.finnish_text format=%s chars=%d", parsed.format, len(parsed.text))
        return await save_text(message, session_factory, settings, breaker, parsed.text)
    book = parsed.book
    chars = sum(c.chars for c in book.chapters)
    if chars < MIN_BOOK_CHARS:
        await message.answer(TOO_SHORT_TEXT)
        return None
    if len(book.chapters) > MAX_CHAPTERS:
        logger.info("event=book.too_many_chapters chapters=%d chars=%d", len(book.chapters), chars)
        # Fallback chunks are the only chapters without a heading.
        if not book.chapters[0].title:
            refusal = TOO_LONG_TEXT
        elif parsed.format == TXT:
            refusal = TOO_MANY_CHAPTERS_TEXT
        else:
            refusal = EBOOK_TOO_MANY_CHAPTERS_TEXT
        await message.answer(refusal.format(count=len(book.chapters), limit=MAX_CHAPTERS))
        return None

    user_id = message.from_user.id
    source_hash = parsed.source_hash
    async with session_factory() as session:
        existing = await find_book(session, user_id, source_hash)
        if existing is not None:
            await _answer_duplicate(message, session, existing)
            return existing.id
        try:
            row = await store_book(
                session,
                user_id,
                parsed.title or _title(document.file_name),
                parsed.text,
                book,
                source_lang=parsed.source_lang,
                source_hash=source_hash,
            )
            await session.commit()
        except IntegrityError:
            # The same file sent twice in a row: both passed find_book, the
            # other upload committed first and uq_books_user_hash stopped
            # this one. Anything else is a real error, not a duplicate.
            await session.rollback()
            existing = await find_book(session, user_id, source_hash)
            if existing is None:
                raise
            logger.info("event=book.duplicate_race book_id=%s", existing.id)
            await _answer_duplicate(message, session, existing)
            return existing.id

    logger.info(
        "event=book.stored book_id=%s format=%s chapters=%d chars=%d lang=%s hash=%s",
        row.id,
        parsed.format,
        len(book.chapters),
        chars,
        row.source_lang,
        source_hash[:12],
    )
    await message.answer(
        f"Книга «{row.title}»: глав - {len(book.chapters)}, "
        f"около {max(1, round(chars / 1000))} тыс. знаков.\n"
        f"{_translate_question(row.source_lang)} Сначала переведу главу 1 - "
        "это несколько минут, следующие главы - по мере чтения.",
        reply_markup=_confirm_keyboard(row.id),
    )
    return row.id


async def _answer_duplicate(message: Message, session: AsyncSession, existing: Book) -> None:
    first = await chapter_by_number(session, existing.id, 1)
    logger.info("event=book.duplicate book_id=%s", existing.id)
    if first is not None and first.status is ChapterStatus.pending:
        await message.answer(
            f"Эта книга уже загружена как «{existing.title}». "
            f"{_translate_question(existing.source_lang)}",
            reply_markup=_confirm_keyboard(existing.id),
        )
    else:
        await message.answer(f"Эта книга уже загружена как «{existing.title}».")


async def _owned_book(session: AsyncSession, book_id: str, user_id: int) -> Book | None:
    book = await session.get(Book, book_id)
    return book if book is not None and book.user_id == user_id else None


@router.callback_query(F.data.startswith("book:yes:"))
async def book_confirm(
    callback: CallbackQuery,
    session_factory: async_sessionmaker[AsyncSession],
    translator: Translator,
) -> None:
    book_id = callback.data.removeprefix("book:yes:")
    async with session_factory() as session:
        book = await _owned_book(session, book_id, callback.from_user.id)
        first = await chapter_by_number(session, book_id, 1) if book else None
        if first is None:
            await callback.answer("Этой книги уже нет.", show_alert=True)
            return
        # Conditional: a double tap queues chapter 1 once.
        queued = await queue_chapter(session, first.id)
        await session.commit()
    await callback.answer()
    if not queued:
        await callback.message.answer("Эта книга уже переводится.")
        return
    logger.info("event=book.confirmed book_id=%s", book_id)
    translator.wake()
    await callback.message.answer(
        f"Перевожу главу 1 книги «{book.title}». Напишу, когда будет готово."
    )


@router.callback_query(F.data.startswith("book:no:"))
async def book_decline(
    callback: CallbackQuery, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    book_id = callback.data.removeprefix("book:no:")
    async with session_factory() as session:
        book = await _owned_book(session, book_id, callback.from_user.id)
        if book is None:
            await callback.answer("Этой книги уже нет.", show_alert=True)
            return
        deleted = await delete_unstarted_book(session, book_id, callback.from_user.id)
        await session.commit()
        if not deleted:
            # Already confirmed (an old message's button, or "yes" a moment
            # ago) - its chapters may be translated and paid for; not
            # deleted by a stray tap.
            await callback.answer("Эта книга уже переводится.", show_alert=True)
            return
    logger.info("event=book.declined book_id=%s", book_id)
    await callback.answer()
    await callback.message.answer("Хорошо, не перевожу. Книгу удалила.")


@router.callback_query(F.data.startswith("book:retry:"))
async def chapter_retry(
    callback: CallbackQuery,
    session_factory: async_sessionmaker[AsyncSession],
    translator: Translator,
) -> None:
    chapter_id = callback.data.removeprefix("book:retry:")
    async with session_factory() as session:
        chapter = await session.get(BookChapter, chapter_id)
        book = (
            await _owned_book(session, chapter.book_id, callback.from_user.id) if chapter else None
        )
        if book is None:
            await callback.answer("Этой книги уже нет.", show_alert=True)
            return
        # Only a failed chapter: queue_chapter also takes pending ones.
        queued = chapter.status is ChapterStatus.failed and await queue_chapter(session, chapter_id)
        await session.commit()
    await callback.answer()
    if not queued:
        await callback.message.answer("Эта глава уже переводится или готова.")
        return
    logger.info("event=book.retry book_id=%s chapter=%d", book.id, chapter.number)
    translator.wake()
    await callback.message.answer(f"Перевожу главу {chapter.number} ещё раз.")
