"""A phrase picked in the reader: 2-4 words in a row, explained and saved
as a card (plan 2026-11-20-kirjakaveri-reader, "П9").

The client names the phrase by its place only - chapter, paragraph and the
first and last word's indices in fst_check.words(paragraph), both included,
as a tap names a word. The words, their sentence and the original's
paragraph come from the database (resolve_phrase): 2 to 4 words of one
sentence, or the request is refused (BadRangeError, 400).

One strict-schema call (reader_phrase, the lookup's model) gives the
phrase's dictionary form (verb in the infinitive, the government as
jostakin / jotakin / johonkin), its translation in context, whether it is a
set expression, and which of the original's numbered sentences the Finnish
one renders - shown as the author wrote them, as for a word. Every word of
the dictionary form is checked by the FST: what it does not know goes to
`unknown_words` (⚠️ in the popup). The answer is kept even then - a name or
a rare word can be real.

Results are cached in lookup_cache (phrase_key: model, schema version, the
phrase, its marked sentence, the original paragraph). Two identical
requests make one call: the second waits on the first's lock (keyed by the
cache key, which the address determines) and finds the cache filled.

➕ saves a kind="pattern" note in the chapter's deck: lemma = the
dictionary form, no part of speech and no forms (so no inflection cards),
example_fi the whole Finnish sentence, example_ru the original's sentence,
meta.surface / phrase_span / is_idiom, origin "reader_phrase". The dedup is
the phrase string itself (canonical_key of a pattern); a double ➕ queues on
one lock per user and address, and the unique index catches the rest.

Logs carry ids, word numbers, cache hits, tokens and time - never the
phrase, the sentence or the answer. The whole path runs with RedactBookText
on (the FST check and cards_save log the words they handle).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kielikaveri.cards_save import DedupState, Usage, save_candidate
from kielikaveri.db.models import Book, BookChapter, LookupCache, NoteKind
from kielikaveri.llm.breaker import CallBreaker, CircuitOpenError
from kielikaveri.reader.cards import CardResult, save_in_chapter_deck
from kielikaveri.reader.lookup import (
    MARK_CLOSE,
    MARK_OPEN,
    KeyedLocks,
    LookupFailedError,
    NoOriginalError,
    NoSuchWordError,
    _book_text_in_flight,
    _store,
)
from kielikaveri.reader.sentences import sentence_of_word, split_sentences, word_span
from kielikaveri.reader.warmup import Warmup
from kielikaveri.translate.fst_check import unknown_words

logger = logging.getLogger(__name__)

MIN_WORDS = 2
MAX_WORDS = 4
ORIGIN = "reader_phrase"


class BadRangeError(Exception):
    """Fewer than 2 or more than 4 words, words outside the paragraph, or
    words of two sentences (400 bad_range)."""


@dataclass(frozen=True)
class PhraseTarget:
    chapter_id: str
    paragraph: int
    start: int
    end: int
    # The phrase as the book spells it: from the first word's first letter
    # to the last word's last one, the gaps between included.
    surface: str
    # The Finnish sentence, plain, and the phrase's [start, end) in it.
    sentence: str
    span: tuple[int, int]
    source_paragraph: str
    source_sentences: list[str]

    @property
    def marked_sentence(self) -> str:
        a, b = self.span
        s = self.sentence
        return s[:a] + MARK_OPEN + s[a:b] + MARK_CLOSE + s[b:]

    @property
    def ids(self) -> str:
        """What the logs say about it: numbers only."""
        return (
            f"chapter_id={self.chapter_id} paragraph={self.paragraph} "
            f"start={self.start} end={self.end}"
        )


def resolve_phrase(chapter: BookChapter, paragraph: int, start: int, end: int) -> PhraseTarget:
    """The phrase and its contexts, from the stored chapter only. Raises
    NoSuchWordError (no such paragraph), NoOriginalError and BadRangeError."""
    fi_paragraphs = chapter.fi_paragraphs or []
    if not 0 <= paragraph < len(fi_paragraphs):
        raise NoSuchWordError("no such paragraph")
    if not MIN_WORDS <= end - start + 1 <= MAX_WORDS:
        raise BadRangeError("2 to 4 words")
    text = fi_paragraphs[paragraph]
    first = word_span(text, start)
    last = word_span(text, end)
    if first is None or last is None:
        raise BadRangeError("outside the paragraph")
    sentence = sentence_of_word(text, start)
    if sentence is None or sentence != sentence_of_word(text, end):
        raise BadRangeError("two sentences")

    sources = chapter.source_paragraphs or []
    source = sources[paragraph] if paragraph < len(sources) else ""
    source_sentences = [source[s:e] for s, e in split_sentences(source)]
    if not source_sentences:
        raise NoOriginalError("no original paragraph")

    s_start, s_end = sentence
    return PhraseTarget(
        chapter_id=chapter.id,
        paragraph=paragraph,
        start=start,
        end=end,
        surface=text[first[0] : last[1]],
        sentence=text[s_start:s_end],
        span=(first[0] - s_start, last[1] - s_start),
        source_paragraph=source,
        source_sentences=source_sentences,
    )


# --- the model ---------------------------------------------------------------------

PHRASE_SCHEMA_NAME = "reader_phrase"
PHRASE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["phrase_fi", "is_idiom", "translation_ru", "source_sentences"],
    "properties": {
        "phrase_fi": {"type": "string"},
        "is_idiom": {"type": "boolean"},
        "translation_ru": {"type": "string"},
        "source_sentences": {"type": "array", "items": {"type": "integer"}},
    },
}

PHRASE_INSTRUCTIONS = f"""\
Ты помогаешь русскоязычной ученице (уровень B1-B2) читать финский перевод \
русской книги. Тебе присылают финское предложение, в котором несколько слов \
подряд отмечены скобками {MARK_OPEN} {MARK_CLOSE}, сами эти слова и \
пронумерованные предложения русского оригинала того же абзаца. Ответь по схеме:
- phrase_fi: отмеченное сочетание в словарной форме, как его записали бы в \
словаре. Глагол - в первом инфинитиве (piti -> pitää), остальные слова - в \
начальной форме, если их форму не требует сам глагол или выражение. Если \
глагол управляет падежом, а отмеченное слово только заполняет это место \
(его можно заменить любым другим), замени его местоимением jokin в том же \
падеже: jostakin, jotakin, johonkin, jollakin, jollekin, jonkin; для людей - \
jostakusta, jotakuta, jollekulle, jonkun. Примеры: «piti huolta lapsista» -> \
«pitää huolta jostakin», «seinään nojaten» -> «nojata johonkin». Слова, без \
которых выражения нет, оставь (pitää kiinni jostakin, lähteä liikkeelle). \
Только настоящие финские \
слова: без сокращений (jtk, jkn), без плюсов и окончаний через дефис. \
Строчными буквами, имена собственные - как в тексте.
- is_idiom: true, если это устойчивое выражение: фразеологизм, глагол с \
управлением или связка, которую учат целиком. false, если слова просто \
стоят рядом (свободное сочетание).
- translation_ru: перевод сочетания в этом предложении, в словарной форме \
(глагол в инфинитиве). Для устойчивого выражения - его русский эквивалент. \
Если в русском оригинале есть слова, которые его переводят, возьми их.
- source_sentences: номера предложений оригинала, которые переводит финское \
предложение. Обычно одно, иногда два соседних.
"""

# Bumped when what the cache keeps changes without the prompt changing.
_RESULT_VERSION = "phrase-1"


def _fingerprint() -> str:
    """The schema version in the cache key: whatever the model is shown."""
    canonical = json.dumps(
        {
            "instructions": PHRASE_INSTRUCTIONS,
            "schema": PHRASE_SCHEMA,
            "result": _RESULT_VERSION,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_FINGERPRINT = _fingerprint()


def phrase_key(model: str, target: PhraseTarget) -> str:
    composite = "\n".join(
        [
            model,
            _FINGERPRINT,
            PHRASE_SCHEMA_NAME,
            target.surface,
            target.marked_sentence,
            hashlib.sha256(target.source_paragraph.encode("utf-8")).hexdigest(),
        ]
    )
    return hashlib.sha256(composite.encode("utf-8")).hexdigest()


def _clean(value: object) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


async def _ask_model(
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    target: PhraseTarget,
    usage: Usage,
) -> dict:
    breaker.check(datetime.now(UTC))
    payload = {
        "sentence_fi": target.marked_sentence,
        "phrase": target.surface,
        "original_sentences": [
            {"n": number, "ru": sentence} for number, sentence in enumerate(target.source_sentences)
        ],
    }
    response = await client.responses.create(
        model=model,
        instructions=PHRASE_INSTRUCTIONS,
        input=json.dumps(payload, ensure_ascii=False),
        text={
            "format": {
                "type": "json_schema",
                "name": PHRASE_SCHEMA_NAME,
                "schema": PHRASE_SCHEMA,
                "strict": True,
            }
        },
    )
    usage.input += response.usage.input_tokens
    usage.output += response.usage.output_tokens
    output = (response.output_text or "").strip()
    if not output:
        raise LookupFailedError("empty response or refusal")
    try:
        answer = json.loads(output)
    except json.JSONDecodeError:
        raise LookupFailedError("response is not JSON") from None
    if not isinstance(answer, dict) or set(answer) != set(PHRASE_SCHEMA["required"]):
        raise LookupFailedError("response does not match the schema")
    phrase_fi = _clean(answer["phrase_fi"])
    translation_ru = _clean(answer["translation_ru"])
    if not phrase_fi or not translation_ru or not isinstance(answer["is_idiom"], bool):
        raise LookupFailedError("response has an empty field")
    return {
        "phrase_fi": phrase_fi,
        "translation_ru": translation_ru,
        "is_idiom": answer["is_idiom"],
        "source_sentences": answer["source_sentences"],
    }


def _sentence_ru(target: PhraseTarget, numbers: object) -> tuple[str, bool]:
    """As reader.lookup._sentence_ru: the named sentences of the original,
    or the whole paragraph (True) when the numbers are unusable."""
    count = len(target.source_sentences)
    items = numbers if isinstance(numbers, list) else []
    chosen = sorted({n for n in items if isinstance(n, int) and not isinstance(n, bool)})
    if not chosen or any(not 0 <= n < count for n in chosen):
        return target.source_paragraph.strip(), True
    return " ".join(target.source_sentences[n] for n in chosen), False


async def _explain(
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    target: PhraseTarget,
    usage: Usage,
    warmup: Warmup | None,
) -> dict:
    try:
        answer = await _ask_model(client, breaker, model, target, usage)
    except CircuitOpenError:
        raise  # refused before any call went out
    except BaseException:
        if warmup is not None:
            warmup.touch()
        raise
    if warmup is not None:
        warmup.touch()
    sentence_ru, fallback = _sentence_ru(target, answer["source_sentences"])
    if fallback:
        logger.warning(
            "event=reader.phrase_source_fallback %s sentences=%d",
            target.ids,
            len(target.source_sentences),
        )
    return {
        "phrase_fi": answer["phrase_fi"],
        "translation_ru": answer["translation_ru"],
        "is_idiom": answer["is_idiom"],
        "sentence_ru": sentence_ru,
    }


async def phrase(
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
    """The /api/phrase answer for `target`, without in_deck (the app adds
    it), plus `cached`. Raises CircuitOpenError (and BudgetExceededError),
    LookupFailedError and OpenAI's errors. `usage` gets this call's tokens
    added (➕ logs them with its own)."""
    key = phrase_key(model, target)
    started = time.monotonic()
    tokens = Usage()
    flag = _book_text_in_flight.set(True)
    try:
        async with locks.hold(key):
            async with session_factory() as session:
                row = await session.get(LookupCache, key)
                cached = row.result if row is not None else None
            if cached is None:
                result = await _explain(client, breaker, model, target, tokens, warmup)
                await _store(session_factory, key, target.chapter_id, model, result)
            else:
                result = cached
        # Each word of the dictionary form, the FST's call - fresh every
        # time: cheap, and never stale after an FST update.
        unknown = await asyncio.to_thread(unknown_words, result["phrase_fi"])
    finally:
        _book_text_in_flight.reset(flag)
    if usage is not None:
        usage.input += tokens.input
        usage.output += tokens.output
    logger.info(
        "event=reader.phrase %s words=%d cached=%s input_tokens=%d output_tokens=%d "
        "is_idiom=%s unknown_words=%d duration_ms=%d",
        target.ids,
        target.end - target.start + 1,
        cached is not None,
        tokens.input,
        tokens.output,
        result["is_idiom"],
        len(unknown),
        (time.monotonic() - started) * 1000,
    )
    return {
        "phrase_fi": result["phrase_fi"],
        "surface": target.surface,
        "translation_ru": result["translation_ru"],
        "is_idiom": result["is_idiom"],
        "sentence_ru": result["sentence_ru"],
        "unknown_words": unknown,
        "cached": cached is not None,
    }


# --- ➕ ------------------------------------------------------------------------------


async def add_phrase_card(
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
    """➕ of a phrase: the cached answer (or a fresh one, same breaker and
    errors as phrase()), saved as a kind="pattern" note in the chapter's
    deck. Raises what phrase() raises; a save that fails on its own is a
    CardResult with status failed."""
    started = time.monotonic()
    usage = Usage()
    flag = _book_text_in_flight.set(True)
    status = "error"
    try:
        key = f"phrase/{user_id}/{target.chapter_id}/{target.paragraph}/{target.start}/{target.end}"
        async with card_locks.hold(key):
            answer = await phrase(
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
                },
            }

            async def save(deck_id: str, name: str, dedup: DedupState) -> CardResult:
                # A pattern has no part of speech: no lemma to settle, no
                # forms, no LLM call - the phrase string is the dedup key.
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
                    origin=ORIGIN,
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
            "event=reader.phrase_card %s status=%s input_tokens=%d output_tokens=%d duration_ms=%d",
            target.ids,
            status,
            usage.input,
            usage.output,
            (time.monotonic() - started) * 1000,
        )
