"""A phrase picked in a Finnish text (plan 2026-11-20-kirjakaveri-reader,
"П11", Т1) - reader/phrase.py for a text with no original.

The model gets the phrase prompt of reader/phrase.py with one addendum:
there is no original, the paragraph is given as context and the answer
carries `sentence_ru`, the sentence's translation, instead of the numbers
of the original's sentences. The translation is shared with the word
lookup's (reader/fi_lookup.py sentence cache): a sentence already
translated is not asked for again.

Everything the user sees goes through phrase.finish, as in a book: the
lemmas are the FST's, nothing invented. As in a book (10.9) the model is
shown each marked word's FST lemmas (phrase.marked_lemmas) and its schema
carries is_proper (a name keeps its sentence-initial capital); a lemma not
among the FST's is shown as the FST's variants joined by " / ", ⚠️ only for
a word the FST has no reading for. ➕ saves into the text's folder
deck (reader/cards.save_in_chapter_deck picks it for a text), with the
sentence's translation as example_ru.

Logs: ids, numbers, cache hits, tokens and time - never the text.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from datetime import UTC, datetime

from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kielikaveri.cards_save import DedupState, Usage, save_candidate
from kielikaveri.db.models import Book, BookChapter, LookupCache, NoteKind
from kielikaveri.llm.breaker import CallBreaker, CircuitOpenError
from kielikaveri.logging_context import user_id_var
from kielikaveri.reader import phrase as book_phrase
from kielikaveri.reader.cards import CardResult, save_in_chapter_deck
from kielikaveri.reader.fi_lookup import (
    SENTENCE_RU_INSTRUCTION,
    cached_sentence,
    clean_sentence_ru,
    finnish_view,
    parse_answer,
    sentence_key,
    store_sentence,
    with_sentence,
    without_source_sentences,
)
from kielikaveri.reader.lookup import (
    KeyedLocks,
    LookupFailedError,
    _book_text_in_flight,
    _store,
)
from kielikaveri.reader.phrase import PhraseTarget, resolve_phrase
from kielikaveri.reader.warmup import Warmup

logger = logging.getLogger(__name__)


def resolve_fi_phrase(chapter: BookChapter, paragraph: int, start: int, end: int) -> PhraseTarget:
    """The phrase; source_paragraph is the Finnish paragraph (the model's
    context). Raises NoSuchWordError and BadRangeError."""
    return resolve_phrase(finnish_view(chapter), paragraph, start, end)  # type: ignore[arg-type]


FI_PHRASE_SCHEMA_NAME = "reader_phrase_fi"
FI_PHRASE_SCHEMA = without_source_sentences(book_phrase.PHRASE_SCHEMA)
FI_PHRASE_SCHEMA_WITH_SENTENCE = with_sentence(FI_PHRASE_SCHEMA)

FI_PHRASE_ADDENDUM = f"""
Особый случай этого запроса: текст написан по-фински, русского оригинала \
нет. Вместо пронумерованных предложений оригинала дан весь абзац \
(paragraph_fi) - только для контекста. Поля source_sentences в схеме нет. \
Переводы (translation_ru, phrase_ru, переводы слов) давай сам, по смыслу \
предложения и абзаца.
{SENTENCE_RU_INSTRUCTION}
"""
FI_PHRASE_INSTRUCTIONS = book_phrase.PHRASE_INSTRUCTIONS + FI_PHRASE_ADDENDUM


def _fingerprint() -> str:
    canonical = json.dumps(
        {
            "instructions": FI_PHRASE_INSTRUCTIONS,
            "schema": FI_PHRASE_SCHEMA,
            "with_sentence": FI_PHRASE_SCHEMA_WITH_SENTENCE,
            "result": book_phrase._RESULT_VERSION,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_FINGERPRINT = _fingerprint()


def fi_phrase_key(model: str, target: PhraseTarget) -> str:
    composite = "\n".join(
        [
            model,
            _FINGERPRINT,
            FI_PHRASE_SCHEMA_NAME,
            target.surface,
            target.marked_sentence,
            hashlib.sha256(target.source_paragraph.encode("utf-8")).hexdigest(),
        ]
    )
    return hashlib.sha256(composite.encode("utf-8")).hexdigest()


async def _ask_model(
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    target: PhraseTarget,
    ask_sentence: bool,
    usage: Usage,
    fst_lemmas: list[list[str]],
) -> dict:
    breaker.check(datetime.now(UTC))
    schema = FI_PHRASE_SCHEMA_WITH_SENTENCE if ask_sentence else FI_PHRASE_SCHEMA
    payload = {
        "paragraph_fi": target.source_paragraph,
        "sentence_fi": target.marked_sentence,
        "phrase": target.surface,
        "sentence_words": [{"n": n, "fi": word} for n, word in enumerate(target.sentence_words)],
        "marked": {
            "start": target.start - target.sentence_first,
            "end": target.end - target.sentence_first,
        },
        # 10.9, as in a book: the lemma is picked from the FST's.
        "marked_words": [
            {"fi": word, "fst_lemmas": lemmas}
            for word, lemmas in zip(target.words, fst_lemmas, strict=True)
        ],
    }
    response = await client.responses.create(
        model=model,
        instructions=FI_PHRASE_INSTRUCTIONS,
        input=json.dumps(payload, ensure_ascii=False),
        text={
            "format": {
                "type": "json_schema",
                "name": FI_PHRASE_SCHEMA_NAME,
                "schema": schema,
                "strict": True,
            }
        },
    )
    usage.input += response.usage.input_tokens
    usage.output += response.usage.output_tokens
    answer = parse_answer(response.output_text, schema)
    is_idiom = answer["is_idiom"]
    phrase_fi = book_phrase._clean(answer["phrase_fi"])
    translation_ru = book_phrase._clean(answer["translation_ru"])
    if not isinstance(is_idiom, bool) or not translation_ru:
        raise LookupFailedError("response has an empty field")
    if is_idiom and not phrase_fi:
        raise LookupFailedError("response has an empty field")
    return {
        "is_idiom": is_idiom,
        "phrase_fi": phrase_fi,
        "translation_ru": translation_ru,
        "words": book_phrase._model_words(answer["words"]),
        "note_ru": book_phrase._clean(answer["note_ru"]),
        "suggestion": book_phrase._model_suggestion(answer["suggestion"]),
        "sentence_ru": clean_sentence_ru(answer["sentence_ru"]) if ask_sentence else None,
    }


async def _explain(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    locks: KeyedLocks,
    target: PhraseTarget,
    usage: Usage,
    warmup: Warmup | None,
) -> tuple[dict, bool]:
    fst_lemmas = await asyncio.to_thread(book_phrase.marked_lemmas, target)
    s_key = sentence_key(model, target.sentence)
    async with locks.hold(s_key):
        sentence_ru = await cached_sentence(session_factory, s_key)
        try:
            answer = await _ask_model(
                client, breaker, model, target, sentence_ru is None, usage, fst_lemmas
            )
        except CircuitOpenError:
            raise
        except BaseException:
            if warmup is not None:
                warmup.touch()
            raise
        if warmup is not None:
            warmup.touch()
        sentence_cached = sentence_ru is not None
        if sentence_ru is None:
            sentence_ru = await store_sentence(
                session_factory, s_key, target.chapter_id, model, answer["sentence_ru"]
            )
    return {**answer, "sentence_ru": sentence_ru}, sentence_cached


async def phrase_fi(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    locks: KeyedLocks,
    target: PhraseTarget,
    warmup: Warmup | None = None,
    *,
    usage: Usage | None = None,
) -> dict:
    """reader.phrase.phrase for a Finnish text: the same answer (with
    `cached`), sentence_ru the sentence's translation."""
    key = fi_phrase_key(model, target)
    started = time.monotonic()
    tokens = Usage()
    sentence_cached = False
    flag = _book_text_in_flight.set(True)
    try:
        async with locks.hold(key):
            async with session_factory() as session:
                row = await session.get(LookupCache, key)
                cached = row.result if row is not None else None
            if cached is None:
                result, sentence_cached = await _explain(
                    session_factory, client, breaker, model, locks, target, tokens, warmup
                )
                await _store(session_factory, key, target.chapter_id, model, result)
            else:
                result = cached
        shown = await asyncio.to_thread(book_phrase.finish, target, result)
    finally:
        _book_text_in_flight.reset(flag)
    if usage is not None:
        usage.input += tokens.input
        usage.output += tokens.output
    logger.info(
        "event=reader.phrase_fi user_id=%s %s words=%d cached=%s sentence_cached=%s "
        "input_tokens=%d "
        "output_tokens=%d is_idiom=%s unknown_words=%d suggestion=%s duration_ms=%d",
        user_id_var.get(),
        target.ids,
        target.end - target.start + 1,
        cached is not None,
        sentence_cached,
        tokens.input,
        tokens.output,
        shown["is_idiom"],
        len(shown["unknown_words"]),
        "yes" if shown["suggestion"] is not None else "no",
        (time.monotonic() - started) * 1000,
    )
    return {
        "phrase_fi": shown["phrase_fi"],
        "surface": target.surface,
        "translation_ru": shown["translation_ru"],
        "is_idiom": shown["is_idiom"],
        "sentence_ru": shown["sentence_ru"],
        "unknown_words": shown["unknown_words"],
        "words": shown["words"],
        "note_ru": shown["note_ru"],
        "suggestion": shown["suggestion"],
        "cached": cached is not None,
    }


async def add_fi_phrase_card(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    phrase_locks: KeyedLocks,
    card_locks: KeyedLocks,
    deck_locks: KeyedLocks,
    warmup: Warmup | None,
    user_id: int,
    chapter: BookChapter,
    book: Book,
    target: PhraseTarget,
) -> CardResult:
    """phrase.add_phrase_card for a Finnish text: into the folder's deck,
    example_ru the sentence's translation."""
    started = time.monotonic()
    usage = Usage()
    flag = _book_text_in_flight.set(True)
    status = "error"
    try:
        key = f"phrase/{user_id}/{target.chapter_id}/{target.paragraph}/{target.start}/{target.end}"
        async with card_locks.hold(key):
            answer = await phrase_fi(
                session_factory,
                client,
                breaker,
                model,
                phrase_locks,
                target,
                warmup,
                usage=usage,
            )
            candidate = {
                "kind": NoteKind.pattern.value,
                "lemma": answer["phrase_fi"],
                "translation_ru": answer["translation_ru"],
                "example_fi": target.sentence,
                "example_ru": answer["sentence_ru"],
                "meta": {
                    "surface": target.surface,
                    "phrase_span": list(target.span),
                    "is_idiom": answer["is_idiom"],
                    "words": answer["words"],
                    "note_ru": answer["note_ru"],
                },
            }

            async def save(deck_id: str, name: str, dedup: DedupState) -> CardResult:
                outcome = await save_candidate(
                    session_factory,
                    client,
                    breaker,
                    model,
                    user_id,
                    deck_id,
                    candidate,
                    dedup,
                    datetime.now(UTC),
                    context=target.sentence,
                    origin=book_phrase.ORIGIN,
                )
                return CardResult(outcome.status, name, outcome.error)

            result = await save_in_chapter_deck(
                session_factory, deck_locks, user_id, chapter, book, save
            )
        status = result.status.value
        return result
    finally:
        _book_text_in_flight.reset(flag)
        logger.info(
            "event=reader.phrase_card_fi user_id=%s %s status=%s input_tokens=%d output_tokens=%d "
            "duration_ms=%d",
            user_id_var.get(),
            target.ids,
            status,
            usage.input,
            usage.output,
            (time.monotonic() - started) * 1000,
        )
