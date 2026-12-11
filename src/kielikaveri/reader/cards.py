"""➕ in the reader's popup: the tapped word saved as a card (plan
2026-11-20-kirjakaveri-reader, "П4").

The client sends the word's place only, as for a lookup. Everything else is
the server's: the lookup's answer (from lookup_cache, or a fresh lookup on a
miss - same breaker, same errors), the chapter's deck ("<book> - гл.N",
found by decks.chapter_id, created on the first ➕), the example (a piece of
the book, reader/excerpt.py) and the shared saving (cards_save): the FST's
lemma and forms, the schema, the dedup.

The order saves money on a word already in the deck: the lemma is settled
and checked for a duplicate before the example is asked for.

A double tap on ➕ gives one card: the two requests queue on one lock per
user and word, and the second finds the first's note (duplicate); two
different words of the same lemma are told apart by the unique index
uq_notes_user_deck_lemma_pos, again a duplicate.

Logs: ids, the outcome, tokens and time - never the word, the lemma, the
sentence or the example. The whole path runs with RedactBookText on, so the
shared code's lines (ingest, morphology, cards_save) are cut to their event
name.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from openai import AsyncOpenAI
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kielikaveri.cards_save import (
    DedupState,
    SaveOutcome,
    SaveStatus,
    Usage,
    settle_lemma,
    store_note,
)
from kielikaveri.db.decks import get_or_create_chapter_deck
from kielikaveri.db.folders import get_or_create_folder_deck
from kielikaveri.db.models import FINNISH, TEXT_KIND, Book, BookChapter, Deck, Folder, Note
from kielikaveri.ingest import SURFACE_FIELD, existing_note_keys
from kielikaveri.llm.breaker import CallBreaker
from kielikaveri.logging_context import user_id_var
from kielikaveri.reader.decks import deck_lock_key
from kielikaveri.reader.excerpt import make_excerpt
from kielikaveri.reader.fi_lookup import lookup_fi
from kielikaveri.reader.lookup import (
    MARK_CLOSE,
    MARK_OPEN,
    KeyedLocks,
    Target,
    _book_text_in_flight,
    lookup,
)
from kielikaveri.reader.warmup import Warmup

logger = logging.getLogger(__name__)


def deck_name(book: Book, chapter: BookChapter) -> str:
    return f"{book.title} - гл.{chapter.number}"


async def in_chapter_deck(
    session_factory: async_sessionmaker[AsyncSession],
    user_id: int,
    chapter_id: str,
    lemma: str,
    pos: str | None,
) -> bool:
    """Whether the chapter's deck has a note of this lemma and part of
    speech - for a text's chapter (П11), its folder's deck. No deck yet -
    False."""
    folder_deck = (
        select(Folder.deck_id)
        .join(Book, Book.folder_id == Folder.id)
        .join(BookChapter, BookChapter.book_id == Book.id)
        .where(BookChapter.id == chapter_id, Book.kind == TEXT_KIND)
        .scalar_subquery()
    )
    async with session_factory() as session:
        found = await session.scalar(
            select(Note.id)
            .join(Deck, Note.deck_id == Deck.id)
            .where(
                or_(Deck.chapter_id == chapter_id, Deck.id == folder_deck),
                # The chapter is the caller's already; this keeps it so
                # however the decks were reached (Р1, defence in depth).
                Note.user_id == user_id,
                Note.lemma == lemma,
                Note.pos == pos,
            )
            .limit(1)
        )
    return found is not None


@dataclass(frozen=True)
class CardResult:
    status: SaveStatus
    deck: str
    # For a failure: the exception behind it (cards_save.SaveOutcome.error).
    error: Exception | None = None


def _sentence_and_span(target: Target) -> tuple[str, tuple[int, int]]:
    """The plain sentence and the word's offsets in it."""
    marked = target.marked_sentence
    start = marked.index(MARK_OPEN)
    end = marked.index(MARK_CLOSE) - len(MARK_OPEN)
    return marked.replace(MARK_OPEN, "").replace(MARK_CLOSE, ""), (start, end)


async def add_card(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    lookup_locks: KeyedLocks,
    card_locks: KeyedLocks,
    deck_locks: KeyedLocks,
    warmup: Warmup | None,
    user_id: int,
    chapter: BookChapter,
    book: Book,
    target: Target,
) -> CardResult:
    """`deck_locks` - the deck screens' (reader/decks.py): the chapter's
    deck is held from the dedup to the INSERT, so 🗂 deleting it waits
    instead of leaving the INSERT a deck that is gone.

    Raises what lookup and the excerpt raise (CircuitOpenError,
    LookupFailedError, OpenAI's errors); a save that fails on its own is a
    CardResult with status failed."""
    started = time.monotonic()
    usage = Usage()
    flag = _book_text_in_flight.set(True)
    status = "error"
    try:
        key = f"{user_id}/{target.chapter_id}/{target.paragraph}/{target.token}"
        async with card_locks.hold(key):
            result = await _add_card(
                session_factory,
                client,
                breaker,
                model,
                lookup_locks,
                deck_locks,
                warmup,
                user_id,
                chapter,
                book,
                target,
                usage,
            )
        status = result.status.value
        return result
    finally:
        _book_text_in_flight.reset(flag)
        logger.info(
            "event=reader.card user_id=%s chapter_id=%s paragraph=%d token=%d status=%s "
            "input_tokens=%d output_tokens=%d duration_ms=%d",
            user_id_var.get(),
            target.chapter_id,
            target.paragraph,
            target.token,
            status,
            usage.input,
            usage.output,
            (time.monotonic() - started) * 1000,
        )


async def _add_card(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    lookup_locks: KeyedLocks,
    deck_locks: KeyedLocks,
    warmup: Warmup | None,
    user_id: int,
    chapter: BookChapter,
    book: Book,
    target: Target,
    usage: Usage,
) -> CardResult:
    explain = lookup_fi if book.source_lang == FINNISH else lookup
    word = await explain(
        session_factory, client, breaker, model, lookup_locks, target, warmup, usage=usage
    )

    async def save(deck_id: str, name: str, dedup: DedupState) -> CardResult:
        return await _save_in_deck(
            session_factory,
            client,
            breaker,
            model,
            warmup,
            user_id,
            target,
            usage,
            word,
            deck_id,
            name,
            dedup,
        )

    return await save_in_chapter_deck(session_factory, deck_locks, user_id, chapter, book, save)


async def save_in_chapter_deck(
    session_factory: async_sessionmaker[AsyncSession],
    deck_locks: KeyedLocks,
    user_id: int,
    chapter: BookChapter,
    book: Book,
    save: Callable[[str, str, DedupState], Awaitable[CardResult]],
) -> CardResult:
    """`save(deck_id, deck_name, dedup)` run in the chapter's deck (created
    on first use), with the deck's lock held from the dedup to the INSERT.
    Shared by ➕ of a word and of a phrase (reader/phrase.py).

    In a text (kind "text", П11) the deck is its folder's - the folder it
    lies in now, read fresh (db/folders.get_or_create_folder_deck)."""
    while True:
        async with session_factory() as session:
            if book.kind == TEXT_KIND:
                deck = await get_or_create_folder_deck(session, user_id, book.id)
            else:
                deck = await get_or_create_chapter_deck(
                    session, user_id, chapter, deck_name(book, chapter)
                )
            await session.commit()
            deck_id, name = deck.id, deck.name
        async with deck_locks.hold(deck_lock_key(deck_id)):
            async with session_factory() as session:
                if await session.get(Deck, deck_id) is None:
                    # Deleted between its creation and the lock: the
                    # next round makes it again, empty.
                    continue
                dedup = DedupState(await existing_note_keys(session, user_id, deck_id=deck_id))
            return await save(deck_id, name, dedup)


async def _save_in_deck(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    warmup: Warmup | None,
    user_id: int,
    target: Target,
    usage: Usage,
    word: dict,
    deck_id: str,
    name: str,
    dedup: DedupState,
) -> CardResult:
    sentence, span = _sentence_and_span(target)

    candidate: dict = {
        "kind": "word",
        "lemma": word["lemma"],
        "pos": word["pos"],
        "translation_ru": word["translation_ru"],
    }
    # As in the lookup: a colloquial spelling says nothing to the FST, the
    # literary lemma is resolved alone; the spelling goes to meta.puhekieli.
    if word["puhekieli"]:
        candidate["meta"] = {"puhekieli": word["puhekieli"]}
    else:
        candidate[SURFACE_FIELD] = target.surface

    now = datetime.now(UTC)
    before = usage.input
    # The whole sentence is the context of the lemma and the forms, as in
    # the lookup - the example is only a piece of it.
    settled = await settle_lemma(
        client, breaker, model, candidate, dedup, now, context=sentence, usage=usage
    )
    _touch_if_called(warmup, usage, before)
    if isinstance(settled, SaveOutcome):
        return CardResult(settled.status, name, settled.error)

    excerpt = await make_excerpt(
        client, breaker, model, sentence, span, word["sentence_ru"], usage, warmup
    )
    before = usage.input
    settled.candidate = {
        **settled.candidate,
        "example_fi": excerpt.example_fi,
        "example_ru": excerpt.example_ru,
    }
    outcome = await store_note(
        session_factory,
        client,
        breaker,
        model,
        user_id,
        deck_id,
        settled,
        dedup,
        now,
        context=sentence,
        usage=usage,
    )
    _touch_if_called(warmup, usage, before)
    return CardResult(outcome.status, name, outcome.error)


def _touch_if_called(warmup: Warmup | None, usage: Usage, before: int) -> None:
    """The lemma and forms settling call OpenAI only now and then; the
    tokens tell whether it did (reader/warmup.py keeps the time)."""
    if warmup is not None and usage.input > before:
        warmup.touch()
