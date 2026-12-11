"""Texts and folders (plan 2026-11-20-kirjakaveri-reader, "П11", Т1) - the
part the reader's API and the bot (Т2) share.

A text is a book of kind "text" in Finnish: its paragraphs are stored as
they came, every chapter done at once, nothing translated. A long text is
cut into chapters like a book (MAX_CHAPTER_CHARS), never inside a
paragraph. fst_flags are counted as for a translation - the words the FST
does not know - minus the words capitalized mid-sentence (likely names:
a Finnish text has no glossary).

Folders are one level; books and texts lie in them alike. "📥 Входящие"
is made on first use and can be neither renamed nor deleted; deleting any
other folder moves what was in it there, its deck stays an ordinary deck.
Renaming a folder renames its deck. "📚 Книги" (books from the bot) is an
ordinary folder.

The same text sent twice is not stored twice: books.source_hash, unique
per user, gives back the stored one (duplicate=True). The hash is of what
was sent; a later edit of the paragraphs does not change it.

The title comes from the model - a few Russian words on what the text is
about - or, without OpenAI or on any failure, from the text's first words:
creating a text never fails because of the model.

Logs carry ids and counts only - never the text, its title or a folder's
name (the user's text, like a book's).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

from openai import AsyncOpenAI
from sqlalchemy import delete, func, literal_column, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kielikaveri.db.books import find_book, text_hash
from kielikaveri.db.folders import (
    BOOKS_NAME,
    INBOX_NAME,
    get_or_create_folder,
    is_folder_name_duplicate_error,
)
from kielikaveri.db.models import (
    BOOK_KIND,
    FINNISH,
    TEXT_KIND,
    Book,
    BookChapter,
    ChapterStatus,
    Deck,
    Folder,
)
from kielikaveri.llm.breaker import CallBreaker
from kielikaveri.logging_context import user_id_var
from kielikaveri.translate.chapters import MAX_CHAPTER_CHARS, chunk_paragraphs
from kielikaveri.translate.fst_check import likely_names, unknown_words, words

logger = logging.getLogger(__name__)

# About three chapters; a message or a page of a photo is far less.
MAX_TEXT_CHARS = 100_000
MAX_FOLDER_NAME = 64
MAX_TITLE = 128
# The fallback title: the first words of the text.
TITLE_WORDS = 6
TITLE_CHARS = 60
# The model's title: the beginning of the text is enough to name it.
TITLE_SAMPLE_CHARS = 3000
TITLE_TIMEOUT_SECONDS = 10.0

TitleMaker = Callable[[str], Awaitable[str | None]]


class NotFoundError(Exception):
    """A folder or text that isn't the user's - it looks like a missing one."""


class ConflictError(Exception):
    """409 with `reason`: duplicate_name, inbox, translating, not_text."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class BadInputError(Exception):
    """422 with `reason`: bad_name, empty, too_long."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# --- text ----------------------------------------------------------------------------


def split_paragraphs(text: str) -> list[str]:
    """Every non-empty line is a paragraph, as in a book (chapters.split_book)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return [line.strip() for line in text.split("\n") if line.strip()]


def check_paragraphs(paragraphs: list[str]) -> None:
    if not any(words(p) for p in paragraphs):
        raise BadInputError("empty")
    if sum(len(p) for p in paragraphs) > MAX_TEXT_CHARS:
        raise BadInputError("too_long")


def fst_flags(paragraphs: list[str]) -> dict[str, list[str]]:
    """{paragraph index: words the FST does not know}, as the translator
    stores them, without likely names. Synchronous and slow on a long text
    (an FST lookup per word): run it in a thread."""
    flags: dict[str, list[str]] = {}
    for index, paragraph in enumerate(paragraphs):
        unknown = unknown_words(paragraph)
        names = set(likely_names(paragraph, unknown))
        flagged = [word for word in unknown if word not in names]
        if flagged:
            flags[str(index)] = flagged
    return flags


def _chunks(paragraphs: list[str]) -> list[list[str]]:
    return [chunk.paragraphs for chunk in chunk_paragraphs(paragraphs, MAX_CHAPTER_CHARS)]


def _chapter_flags(chunks: list[list[str]]) -> list[dict[str, list[str]]]:
    return [fst_flags(chunk) for chunk in chunks]


def fallback_title(paragraphs: list[str]) -> str:
    """The text's first words: "Kela maksaa asumistukea …"."""
    found = words(" ".join(paragraphs[:3]))
    title = " ".join(found[:TITLE_WORDS])
    if len(title) > TITLE_CHARS:
        title = title[:TITLE_CHARS].rsplit(" ", 1)[0] or title[:TITLE_CHARS]
    if len(found) > TITLE_WORDS or len(title) < len(" ".join(found[:TITLE_WORDS])):
        title += " …"
    return title or "Текст"


TITLE_SCHEMA_NAME = "text_title"
TITLE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title"],
    "properties": {"title": {"type": "string"}},
}
TITLE_INSTRUCTIONS = """\
Тебе присылают начало финского текста. Придумай ему короткое название по-русски: \
3-6 слов, по смыслу, как заголовок заметки. Без кавычек, без точки в конце.
"""
_TITLE_JUNK = " \t\n\r\"'«»„“”.!?:;-–—"


async def model_title(client: AsyncOpenAI, breaker: CallBreaker, model: str, text: str) -> str:
    """The model's title for the text. Raises on anything wrong (the
    breaker, OpenAI, a timeout, an empty or broken answer): make_title
    turns that into the fallback."""
    breaker.check(datetime.now(UTC))
    response = await asyncio.wait_for(
        client.responses.create(
            model=model,
            instructions=TITLE_INSTRUCTIONS,
            input=text[:TITLE_SAMPLE_CHARS],
            text={
                "format": {
                    "type": "json_schema",
                    "name": TITLE_SCHEMA_NAME,
                    "schema": TITLE_SCHEMA,
                    "strict": True,
                }
            },
        ),
        TITLE_TIMEOUT_SECONDS,
    )
    answer = json.loads((response.output_text or "").strip())
    title = " ".join(str(answer["title"]).split()).strip(_TITLE_JUNK)
    if not title or len(title) > TITLE_CHARS:
        raise ValueError("unusable title")
    logger.info(
        "event=texts.title user_id=%s input_tokens=%d output_tokens=%d",
        user_id_var.get(),
        response.usage.input_tokens,
        response.usage.output_tokens,
    )
    return title


def title_maker(client: AsyncOpenAI, breaker: CallBreaker, model: str) -> TitleMaker:
    async def make(text: str) -> str | None:
        return await model_title(client, breaker, model, text)

    return make


async def _title(paragraphs: list[str], maker: TitleMaker | None) -> tuple[str, str]:
    """(title, "model" | "fallback")."""
    if maker is not None:
        try:
            title = await maker("\n".join(paragraphs))
        except Exception as exc:  # noqa: BLE001 - the fallback is the answer
            # The class only: an API or JSON error's message can quote the text.
            logger.warning("event=texts.title_failed error=%s", type(exc).__name__)
        else:
            if title:
                return title[:MAX_TITLE], "model"
    return fallback_title(paragraphs), "fallback"


# --- JSON ----------------------------------------------------------------------------


async def _chapters_of(session: AsyncSession, book_ids: list[str]) -> dict[str, list[dict]]:
    rows = (
        await session.execute(
            select(
                BookChapter.book_id,
                BookChapter.id,
                BookChapter.number,
                BookChapter.part,
                BookChapter.title,
                BookChapter.status,
            )
            .where(BookChapter.book_id.in_(book_ids))
            .order_by(BookChapter.number)
        )
    ).all()
    chapters: dict[str, list[dict]] = {book_id: [] for book_id in book_ids}
    for row in rows:
        chapters[row.book_id].append(
            {
                "id": row.id,
                "number": row.number,
                "part": row.part,
                "title": row.title,
                "status": row.status.value,
            }
        )
    return chapters


def _text_json(book: Book, chapters: list[dict]) -> dict:
    return {
        "id": book.id,
        "kind": book.kind,
        "title": book.title,
        "source_lang": book.source_lang,
        "folder_id": book.folder_id,
        "created_at": book.created_at.isoformat(),
        "chapters": chapters,
    }


async def text_json(session: AsyncSession, book: Book) -> dict:
    return _text_json(book, (await _chapters_of(session, [book.id]))[book.id])


def _folder_json(folder: Folder, count: int) -> dict:
    return {
        "id": folder.id,
        "name": folder.name,
        "is_inbox": folder.name == INBOX_NAME,
        "texts": count,
        "deck_id": folder.deck_id,
    }


async def _count(session: AsyncSession, folder_id: str) -> int:
    return await session.scalar(
        select(func.count()).select_from(Book).where(Book.folder_id == folder_id)
    )


# --- folders -------------------------------------------------------------------------


async def _own_folder(session: AsyncSession, user_id: int, folder_id: str) -> Folder:
    folder = await session.get(Folder, folder_id)
    if folder is None or folder.user_id != user_id:
        raise NotFoundError
    return folder


async def _own_text(session: AsyncSession, user_id: int, text_id: str) -> Book:
    book = await session.get(Book, text_id)
    if book is None or book.user_id != user_id:
        raise NotFoundError
    return book


async def place_orphans(session: AsyncSession, user_id: int) -> int:
    """Rows written without a folder (tests, the CLI, anything past
    store_book and create_text): books into "📚 Книги", texts into
    "📥 Входящие". Flushes. The number placed."""
    placed = 0
    for kind, name in ((BOOK_KIND, BOOKS_NAME), (TEXT_KIND, INBOX_NAME)):
        orphans = select(Book.id).where(
            Book.user_id == user_id, Book.folder_id.is_(None), Book.kind == kind
        )
        if await session.scalar(orphans.limit(1)) is None:
            continue
        folder = await get_or_create_folder(session, user_id, name)
        result = await session.execute(
            update(Book)
            .where(Book.user_id == user_id, Book.folder_id.is_(None), Book.kind == kind)
            .values(folder_id=folder.id)
            .execution_options(synchronize_session=False)
        )
        placed += result.rowcount
    return placed


async def list_folders(session_factory: async_sessionmaker[AsyncSession], user_id: int) -> dict:
    async with session_factory() as session:
        inbox = await get_or_create_folder(session, user_id, INBOX_NAME)
        placed = await place_orphans(session, user_id)
        await session.commit()
        folders = (
            await session.scalars(
                select(Folder)
                .where(Folder.user_id == user_id)
                .order_by(Folder.created_at, literal_column("folders.rowid"))
            )
        ).all()
        counts = dict(
            (
                await session.execute(
                    select(Book.folder_id, func.count())
                    .where(Book.user_id == user_id)
                    .group_by(Book.folder_id)
                )
            ).all()
        )
    ordered = [inbox] + [f for f in folders if f.id != inbox.id]
    logger.info("event=texts.folders count=%d placed=%d", len(ordered), placed)
    return {"folders": [_folder_json(f, counts.get(f.id, 0)) for f in ordered]}


def clean_folder_name(value: str) -> str:
    name = " ".join(value.split())
    if not 1 <= len(name) <= MAX_FOLDER_NAME:
        raise BadInputError("bad_name")
    return name


async def create_folder(
    session_factory: async_sessionmaker[AsyncSession], user_id: int, name: str
) -> dict:
    name = clean_folder_name(name)
    async with session_factory() as session:
        folder = Folder(user_id=user_id, name=name)
        session.add(folder)
        try:
            await session.commit()
        except IntegrityError as error:
            if is_folder_name_duplicate_error(error):
                raise ConflictError("duplicate_name") from None
            raise
        body = _folder_json(folder, 0)
    logger.info("event=texts.folder_create folder_id=%s", folder.id)
    return {"folder": body}


async def rename_folder(
    session_factory: async_sessionmaker[AsyncSession], user_id: int, folder_id: str, name: str
) -> dict:
    """The folder and its deck. "📥 Входящие" keeps its name (409 inbox)."""
    name = clean_folder_name(name)
    async with session_factory() as session:
        folder = await _own_folder(session, user_id, folder_id)
        if folder.name == INBOX_NAME:
            raise ConflictError("inbox")
        folder.name = name
        if folder.deck_id is not None:
            deck = await session.get(Deck, folder.deck_id)
            if deck is not None:
                deck.name = name
        try:
            await session.commit()
        except IntegrityError as error:
            if is_folder_name_duplicate_error(error):
                raise ConflictError("duplicate_name") from None
            raise
        body = _folder_json(folder, await _count(session, folder.id))
    logger.info("event=texts.folder_rename folder_id=%s", folder_id)
    return {"folder": body}


async def delete_folder(
    session_factory: async_sessionmaker[AsyncSession], user_id: int, folder_id: str
) -> dict:
    """What was in it goes to "📥 Входящие"; the deck stays, an ordinary
    deck now. "📥 Входящие" itself - 409 inbox."""
    async with session_factory() as session:
        folder = await _own_folder(session, user_id, folder_id)
        if folder.name == INBOX_NAME:
            raise ConflictError("inbox")
        inbox = await get_or_create_folder(session, user_id, INBOX_NAME)
        moved = await session.execute(
            update(Book)
            .where(Book.folder_id == folder_id, Book.user_id == user_id)
            .values(folder_id=inbox.id)
            .execution_options(synchronize_session=False)
        )
        result = await session.execute(
            delete(Folder).where(Folder.id == folder_id, Folder.user_id == user_id)
        )
        if result.rowcount == 0:
            await session.rollback()
            raise NotFoundError
        await session.commit()
    logger.info("event=texts.folder_delete folder_id=%s moved=%d", folder_id, moved.rowcount)
    return {"moved": moved.rowcount}


async def folder_texts(
    session_factory: async_sessionmaker[AsyncSession], user_id: int, folder_id: str
) -> dict:
    async with session_factory() as session:
        folder = await _own_folder(session, user_id, folder_id)
        books = (
            await session.scalars(
                select(Book)
                .where(Book.folder_id == folder_id, Book.user_id == user_id)
                .order_by(Book.created_at.desc(), literal_column("books.rowid").desc())
            )
        ).all()
        chapters = await _chapters_of(session, [b.id for b in books])
        body = {
            "folder": _folder_json(folder, len(books)),
            "texts": [_text_json(b, chapters[b.id]) for b in books],
        }
    logger.info("event=texts.list folder_id=%s count=%d", folder_id, len(books))
    return body


# --- texts ---------------------------------------------------------------------------


async def create_text(
    session_factory: async_sessionmaker[AsyncSession],
    user_id: int,
    text: str,
    *,
    folder_id: str | None = None,
    make_title: TitleMaker | None = None,
) -> tuple[dict, bool]:
    """A Finnish text stored for reading: (its Text JSON, duplicate).

    `folder_id` None - "📥 Входящие"; someone else's folder - NotFoundError.
    The same text again gives back the stored one, wherever it lies now.
    The title is the model's (`make_title`) or the first words."""
    paragraphs = split_paragraphs(text)
    check_paragraphs(paragraphs)
    source_hash = text_hash("\n".join(paragraphs))
    async with session_factory() as session:
        if folder_id is not None:
            await _own_folder(session, user_id, folder_id)
        existing = await find_book(session, user_id, source_hash)
        if existing is not None:
            logger.info("event=texts.duplicate text_id=%s", existing.id)
            return await text_json(session, existing), True

    chunks = _chunks(paragraphs)
    flags = await asyncio.to_thread(_chapter_flags, chunks)
    title, title_source = await _title(paragraphs, make_title)

    async with session_factory() as session:
        if folder_id is None:
            folder = await get_or_create_folder(session, user_id, INBOX_NAME)
        else:
            # Checked again: the folder may have gone while the model named the text.
            folder = await _own_folder(session, user_id, folder_id)
        now = datetime.now(UTC)
        book = Book(
            user_id=user_id,
            title=title,
            source_lang=FINNISH,
            source_hash=source_hash,
            front_matter=[],
            kind=TEXT_KIND,
            folder_id=folder.id,
        )
        session.add(book)
        try:
            await session.flush()
        except IntegrityError:
            # The same text twice at once: the other one is stored first -
            # or the folder was deleted just now (its FK): 404, as before.
            await session.rollback()
            if folder_id is not None:
                await _own_folder(session, user_id, folder_id)
            existing = await find_book(session, user_id, source_hash)
            if existing is None:
                raise
            logger.info("event=texts.duplicate_race text_id=%s", existing.id)
            return await text_json(session, existing), True
        session.add_all(
            BookChapter(
                book_id=book.id,
                number=number,
                part=None,
                title="",
                source_paragraphs=[],
                fi_paragraphs=chunk,
                fst_flags=chunk_flags,
                review_issues=[],
                status=ChapterStatus.done,
                translated_at=now,
            )
            for number, (chunk, chunk_flags) in enumerate(zip(chunks, flags, strict=True), 1)
        )
        await session.commit()
        body = await text_json(session, book)
    logger.info(
        "event=texts.create text_id=%s chapters=%d paragraphs=%d chars=%d title=%s",
        book.id,
        len(chunks),
        len(paragraphs),
        sum(len(p) for p in paragraphs),
        title_source,
    )
    return body, False


async def get_text(
    session_factory: async_sessionmaker[AsyncSession], user_id: int, text_id: str
) -> dict:
    async with session_factory() as session:
        book = await _own_text(session, user_id, text_id)
        return {"text": await text_json(session, book)}


def clean_title(value: str) -> str:
    title = " ".join(value.split())
    if not 1 <= len(title) <= MAX_TITLE:
        raise BadInputError("bad_name")
    return title


async def update_text(
    session_factory: async_sessionmaker[AsyncSession],
    user_id: int,
    text_id: str,
    *,
    title: str | None = None,
    folder_id: str | None = None,
) -> dict:
    """Rename and/or move a text or a book. Cards stay where they are."""
    if title is not None:
        title = clean_title(title)
    async with session_factory() as session:
        book = await _own_text(session, user_id, text_id)
        if folder_id is not None:
            book.folder_id = (await _own_folder(session, user_id, folder_id)).id
        if title is not None:
            book.title = title
        await session.commit()
        body = await text_json(session, book)
    logger.info(
        "event=texts.update text_id=%s title=%s move=%s",
        text_id,
        title is not None,
        folder_id is not None,
    )
    return {"text": body}


async def delete_text(
    session_factory: async_sessionmaker[AsyncSession], user_id: int, text_id: str
) -> None:
    """The text (or book) and its chapters; cards and decks stay - a
    chapter's deck loses its chapter (decks.chapter_id SET NULL), the
    lookup cache goes with the chapters (CASCADE). A book with a chapter
    queued or translating - 409 translating."""
    async with session_factory() as session:
        book = await _own_text(session, user_id, text_id)
        busy = await session.scalar(
            select(BookChapter.id)
            .where(
                BookChapter.book_id == book.id,
                BookChapter.status.in_((ChapterStatus.queued, ChapterStatus.translating)),
            )
            .limit(1)
        )
        if busy is not None:
            raise ConflictError("translating")
        await session.execute(delete(BookChapter).where(BookChapter.book_id == book.id))
        result = await session.execute(
            delete(Book).where(Book.id == book.id, Book.user_id == user_id)
        )
        if result.rowcount == 0:
            await session.rollback()
            raise NotFoundError
        await session.commit()
    logger.info("event=texts.delete text_id=%s", text_id)


async def _own_editable(session: AsyncSession, user_id: int, text_id: str) -> Book:
    book = await _own_text(session, user_id, text_id)
    if book.kind != TEXT_KIND:
        raise ConflictError("not_text")
    return book


async def _paragraphs_of(session: AsyncSession, book_id: str) -> list[str]:
    chapters = await _chapter_rows(session, book_id)
    return [p for chapter in chapters for p in chapter.fi_paragraphs or []]


async def text_paragraphs(
    session_factory: async_sessionmaker[AsyncSession], user_id: int, text_id: str
) -> dict:
    async with session_factory() as session:
        book = await _own_editable(session, user_id, text_id)
        paragraphs = await _paragraphs_of(session, book.id)
        return {"id": book.id, "title": book.title, "paragraphs": paragraphs}


async def _chapter_rows(session: AsyncSession, book_id: str) -> list[BookChapter]:
    return list(
        (
            await session.scalars(
                select(BookChapter)
                .where(BookChapter.book_id == book_id)
                .order_by(BookChapter.number)
            )
        ).all()
    )


async def _replace_chapters(
    session: AsyncSession,
    book: Book,
    chunks: list[list[str]],
    flags: list[dict[str, list[str]]],
) -> None:
    """The text's chapters made `chunks`: chapters keep their ids by number
    (the reader's open chapter stays valid), extra ones go. No commit."""
    chapters = await _chapter_rows(session, book.id)
    now = datetime.now(UTC)
    for number, (chunk, chunk_flags) in enumerate(zip(chunks, flags, strict=True), 1):
        if number <= len(chapters):
            chapter = chapters[number - 1]
            chapter.fi_paragraphs = chunk
            chapter.fst_flags = chunk_flags
        else:
            session.add(
                BookChapter(
                    book_id=book.id,
                    number=number,
                    part=None,
                    title="",
                    source_paragraphs=[],
                    fi_paragraphs=chunk,
                    fst_flags=chunk_flags,
                    review_issues=[],
                    status=ChapterStatus.done,
                    translated_at=now,
                )
            )
    extra = [c.id for c in chapters[len(chunks) :]]
    if extra:
        await session.execute(delete(BookChapter).where(BookChapter.id.in_(extra)))


async def save_paragraphs(
    session_factory: async_sessionmaker[AsyncSession],
    user_id: int,
    text_id: str,
    paragraphs: list[str],
) -> dict:
    """The text's paragraphs replaced, cut into chapters again, fst_flags
    counted again. Chapters keep their ids by number (the reader's open
    chapter stays valid); cards are not touched."""
    cleaned = [line for p in paragraphs for line in split_paragraphs(p)]
    check_paragraphs(cleaned)
    async with session_factory() as session:
        await _own_editable(session, user_id, text_id)
    chunks = _chunks(cleaned)
    flags = await asyncio.to_thread(_chapter_flags, chunks)
    async with session_factory() as session:
        book = await _own_editable(session, user_id, text_id)
        await _replace_chapters(session, book, chunks, flags)
        await session.commit()
        body = await text_json(session, book)
    logger.info(
        "event=texts.edit text_id=%s chapters=%d paragraphs=%d",
        text_id,
        len(chunks),
        len(cleaned),
    )
    return {"text": body}


# --- instructions (Т4) ---------------------------------------------------------------
# What a Russian instruction does with a text ("положи в папку YKI", "назови
# …", "это продолжение"), the same operations as the app's buttons. The
# model only names the action; the target and the folder are found here, by
# the user's id: nothing reaches another user's rows.

# "The last text" of an instruction: the newest stored this long ago at most.
RECENT_TEXT = timedelta(minutes=30)
# Without one, the instruction asks which of this many newest.
PICK_TEXTS = 3


class NoFolderError(Exception):
    """No folder of the user's by that name: the bot asks to create it."""


def _newest(user_id: int):
    return (
        select(Book)
        .where(Book.user_id == user_id)
        .order_by(Book.created_at.desc(), literal_column("books.rowid").desc())
    )


async def recent_texts(
    session_factory: async_sessionmaker[AsyncSession], user_id: int, limit: int = PICK_TEXTS
) -> list[dict]:
    """The user's newest texts and books, newest first."""
    async with session_factory() as session:
        books = (await session.scalars(_newest(user_id).limit(limit))).all()
        chapters = await _chapters_of(session, [b.id for b in books])
        return [_text_json(b, chapters[b.id]) for b in books]


async def latest_text(
    session_factory: async_sessionmaker[AsyncSession],
    user_id: int,
    now: datetime,
    within: timedelta = RECENT_TEXT,
) -> dict | None:
    """The newest text or book, if stored within `within` before `now`."""
    async with session_factory() as session:
        book = await session.scalar(
            _newest(user_id).where(Book.created_at >= now - within).limit(1)
        )
        return None if book is None else await text_json(session, book)


def _name_key(name: str) -> str:
    """A folder's name as the user would say it: "📥 Входящие" is "входящие"."""
    return " ".join(re.sub(r"[^\w\s-]", " ", name).casefold().split())


async def _folder_named(session: AsyncSession, user_id: int, name: str) -> Folder | None:
    key = _name_key(name)
    folders = (await session.scalars(select(Folder).where(Folder.user_id == user_id))).all()
    exact = [f for f in folders if f.name == name]
    if exact:
        return exact[0]
    return next((f for f in folders if key and _name_key(f.name) == key), None)


async def move_to_folder_named(
    session_factory: async_sessionmaker[AsyncSession],
    user_id: int,
    text_id: str,
    name: str,
    *,
    create: bool = False,
) -> dict:
    """The text (or book) into the user's folder `name` (emoji and case
    aside): {"text", "folder"}. No such folder - NoFolderError, or with
    `create` a new one. Cards stay where they are, as update_text."""
    name = clean_folder_name(name)
    async with session_factory() as session:
        await _own_text(session, user_id, text_id)
        folder = await _folder_named(session, user_id, name)
    if folder is None:
        if not create:
            raise NoFolderError(name)
        try:
            folder_id = (await create_folder(session_factory, user_id, name))["folder"]["id"]
        except ConflictError:
            # Made at the same moment by another tap: that one is ours too.
            async with session_factory() as session:
                found = await _folder_named(session, user_id, name)
            if found is None:
                raise
            folder_id = found.id
    else:
        folder_id = folder.id
    body = await update_text(session_factory, user_id, text_id, folder_id=folder_id)
    async with session_factory() as session:
        folder = await _own_folder(session, user_id, folder_id)
        body["folder"] = _folder_json(folder, await _count(session, folder.id))
    return body


async def _previous_text(session: AsyncSession, user_id: int, book: Book) -> Book | None:
    """The user's text stored just before `book`."""
    texts = (await session.scalars(_newest(user_id).where(Book.kind == TEXT_KIND))).all()
    ids = [t.id for t in texts]
    index = ids.index(book.id)
    return texts[index + 1] if index + 1 < len(texts) else None


async def append_to_previous(
    session_factory: async_sessionmaker[AsyncSession], user_id: int, text_id: str
) -> dict:
    """«Это продолжение»: the text's paragraphs go to the end of the user's
    text stored before it, and the text itself is deleted - in one
    transaction. Cards and decks are not touched. {"text": the previous}.
    A book - 409 not_text; nothing before it - 409 no_previous; together
    too long - 422 too_long."""
    async with session_factory() as session:
        book = await _own_editable(session, user_id, text_id)
        previous = await _previous_text(session, user_id, book)
        if previous is None:
            raise ConflictError("no_previous")
        previous_id = previous.id
        combined = await _paragraphs_of(session, previous_id) + await _paragraphs_of(
            session, book.id
        )
    check_paragraphs(combined)
    chunks = _chunks(combined)
    flags = await asyncio.to_thread(_chapter_flags, chunks)
    async with session_factory() as session:
        book = await _own_editable(session, user_id, text_id)
        previous = await _own_editable(session, user_id, previous_id)
        await _replace_chapters(session, previous, chunks, flags)
        await session.execute(delete(BookChapter).where(BookChapter.book_id == book.id))
        result = await session.execute(
            delete(Book).where(Book.id == book.id, Book.user_id == user_id)
        )
        if result.rowcount == 0:
            await session.rollback()
            raise NotFoundError
        await session.commit()
        body = await text_json(session, previous)
    logger.info(
        "event=texts.append text_id=%s into=%s paragraphs=%d",
        text_id,
        previous_id,
        len(combined),
    )
    return {"text": body}
