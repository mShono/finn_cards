"""A tapped word in a Finnish text (plan 2026-11-20-kirjakaveri-reader,
"П11", Т1) - the counterpart of reader/lookup.py for a book with nothing
behind it: source_lang "fi", no original, no translation.

What a book takes from its original - the sentence in Russian - the model
gives here: it is sent the whole paragraph as context (who "hän" is, what
"se" points back to) and the sentence with the word in ⟦⟧, and answers
about the word and with `sentence_ru`, the sentence's translation.

The sentence's translation is cached on its own (sentence_key: the model
and the sentence's hash, in lookup_cache next to the word answers), so a
second tap in the same sentence - another word, or a phrase
(reader/fi_phrase.py) - takes it from there: its call is made with a schema
without sentence_ru. One translation per sentence: what was stored first
is what every answer shows.

The address, the cache of the word's answer, the lemma brought to the
FST's (ingest.resolve_note_lemma), the locks and the log are as in
reader/lookup.py; so are the errors. The resolve_* functions give the
lookup's own Target (fi_phrase.resolve_fi_phrase: PhraseTarget): the Finnish paragraph stands where a
book has its original, which puts the context into every cache key.

Logs: ids, numbers, cache hits, tokens and time - never the word, the
sentence or the answer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from openai import AsyncOpenAI
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kielikaveri.cards_save import Usage
from kielikaveri.db.models import BookChapter, LookupCache
from kielikaveri.ingest import resolve_note_lemma
from kielikaveri.llm.breaker import CallBreaker, CircuitOpenError
from kielikaveri.logging_context import user_id_var
from kielikaveri.reader.lookup import (
    LOOKUP_SCHEMA,
    MARK_CLOSE,
    MARK_OPEN,
    KeyedLocks,
    LookupFailedError,
    Target,
    _book_text_in_flight,
    _store,
    resolve_target,
)
from kielikaveri.reader.warmup import Warmup

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _FinnishView:
    """A chapter of a Finnish text as resolve_target and resolve_phrase read
    it: the Finnish paragraph stands in for the original."""

    id: str
    fi_paragraphs: list
    source_paragraphs: list
    fst_flags: dict | None


def finnish_view(chapter: BookChapter) -> _FinnishView:
    paragraphs = chapter.fi_paragraphs or []
    return _FinnishView(chapter.id, paragraphs, paragraphs, chapter.fst_flags)


def resolve_fi_target(chapter: BookChapter, paragraph: int, token: int) -> Target:
    """The tapped word; source_paragraph is the Finnish paragraph (the
    model's context). Raises NoSuchWordError."""
    return resolve_target(finnish_view(chapter), paragraph, token)  # type: ignore[arg-type]


def plain(marked: str) -> str:
    return marked.replace(MARK_OPEN, "").replace(MARK_CLOSE, "")


# --- the sentence's translation --------------------------------------------------------

# Bumped when the way the translation is asked for changes.
SENTENCE_VERSION = "fi-sentence-1"


def sentence_key(model: str, sentence: str) -> str:
    digest = hashlib.sha256(sentence.encode("utf-8")).hexdigest()
    composite = f"sentence_ru\n{SENTENCE_VERSION}\n{model}\n{digest}"
    return hashlib.sha256(composite.encode("utf-8")).hexdigest()


async def cached_sentence(
    session_factory: async_sessionmaker[AsyncSession], key: str
) -> str | None:
    async with session_factory() as session:
        row = await session.get(LookupCache, key)
    if row is None:
        return None
    value = row.result.get("sentence_ru")
    return value if isinstance(value, str) and value else None


async def store_sentence(
    session_factory: async_sessionmaker[AsyncSession],
    key: str,
    chapter_id: str,
    model: str,
    sentence_ru: str,
) -> str:
    """Keeps the translation unless one is there already, and gives back
    the one that is kept: every answer shows the same."""
    async with session_factory() as session:
        try:
            await session.execute(
                insert(LookupCache)
                .values(
                    key=key, chapter_id=chapter_id, model=model, result={"sentence_ru": sentence_ru}
                )
                .on_conflict_do_nothing()
            )
            await session.commit()
        except IntegrityError:
            # The text was deleted meanwhile: shown, not kept.
            logger.info("event=reader.sentence_not_cached chapter_id=%s", chapter_id)
            return sentence_ru
    return await cached_sentence(session_factory, key) or sentence_ru


SENTENCE_RU_INSTRUCTION = (
    "- sentence_ru (если это поле есть в схеме): перевод на русский всего предложения, "
    "в котором стоят скобки (сами скобки не переводи), литературно и по смыслу абзаца: "
    "кто «он», что «это». Только это предложение, не абзац."
)


def with_sentence(schema: dict) -> dict:
    """The schema with sentence_ru added as its last field."""
    return {
        **schema,
        "required": [*schema["required"], "sentence_ru"],
        "properties": {**schema["properties"], "sentence_ru": {"type": "string"}},
    }


def without_source_sentences(schema: dict) -> dict:
    return {
        **schema,
        "required": [name for name in schema["required"] if name != "source_sentences"],
        "properties": {
            name: value
            for name, value in schema["properties"].items()
            if name != "source_sentences"
        },
    }


def parse_answer(output: str | None, schema: dict) -> dict:
    output = (output or "").strip()
    if not output:
        raise LookupFailedError("empty response or refusal")
    try:
        answer = json.loads(output)
    except json.JSONDecodeError:
        raise LookupFailedError("response is not JSON") from None
    if not isinstance(answer, dict) or set(answer) != set(schema["required"]):
        raise LookupFailedError("response does not match the schema")
    return answer


def clean_sentence_ru(value: object) -> str:
    text = " ".join(value.split()) if isinstance(value, str) else ""
    if not text:
        raise LookupFailedError("response has an empty field")
    return text


# --- the word ------------------------------------------------------------------------

FI_LOOKUP_SCHEMA_NAME = "reader_lookup_fi"
FI_LOOKUP_SCHEMA = without_source_sentences(LOOKUP_SCHEMA)
FI_LOOKUP_SCHEMA_WITH_SENTENCE = with_sentence(FI_LOOKUP_SCHEMA)

FI_LOOKUP_INSTRUCTIONS = f"""\
Ты помогаешь русскоязычной ученице (уровень B1-B2) читать финский текст. \
Тебе присылают абзац текста (paragraph_fi) - только для контекста, - \
предложение из него, в котором одно слово отмечено скобками {MARK_OPEN} \
{MARK_CLOSE}, и само это слово. Ответь по схеме:
- lemma: словарная форма отмеченного слова, литературная. Если слово \
разговорное (puhekieli: mä, sä, oon, tuu, mennää), lemma - литературная \
лемма (mä -> minä, oon -> olla).
- puhekieli: если слово разговорное, его форма ровно как в тексте; иначе null.
- pos: часть речи леммы.
- form_ru: разбор формы по-русски, коротко: падеж и число или время, лицо и \
наклонение, и смысл формы в кавычках. Пример для talossa: «инессив ед. ч., \
„в доме“». Для начальной формы так и напиши: «начальная форма».
- translation_ru: перевод слова в этом предложении, с учётом абзаца, в \
начальной форме.
{SENTENCE_RU_INSTRUCTION}
"""


def _fingerprint() -> str:
    canonical = json.dumps(
        {
            "instructions": FI_LOOKUP_INSTRUCTIONS,
            "schema": FI_LOOKUP_SCHEMA,
            "with_sentence": FI_LOOKUP_SCHEMA_WITH_SENTENCE,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_FINGERPRINT = _fingerprint()


def fi_lookup_key(model: str, target: Target) -> str:
    composite = "\n".join(
        [
            model,
            _FINGERPRINT,
            FI_LOOKUP_SCHEMA_NAME,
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
    target: Target,
    ask_sentence: bool,
    usage: Usage,
) -> dict:
    breaker.check(datetime.now(UTC))
    schema = FI_LOOKUP_SCHEMA_WITH_SENTENCE if ask_sentence else FI_LOOKUP_SCHEMA
    payload = {
        "paragraph_fi": target.source_paragraph,
        "sentence_fi": target.marked_sentence,
        "word": target.surface,
    }
    response = await client.responses.create(
        model=model,
        instructions=FI_LOOKUP_INSTRUCTIONS,
        input=json.dumps(payload, ensure_ascii=False),
        text={
            "format": {
                "type": "json_schema",
                "name": FI_LOOKUP_SCHEMA_NAME,
                "schema": schema,
                "strict": True,
            }
        },
    )
    usage.input += response.usage.input_tokens
    usage.output += response.usage.output_tokens
    answer = parse_answer(response.output_text, schema)
    if ask_sentence:
        answer["sentence_ru"] = clean_sentence_ru(answer["sentence_ru"])
    return answer


async def _explain(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    locks: KeyedLocks,
    target: Target,
    usage: Usage,
    warmup: Warmup | None,
) -> tuple[dict, bool]:
    """(the answer to cache, whether the sentence came from the cache)."""
    sentence = plain(target.marked_sentence)
    s_key = sentence_key(model, sentence)
    # One translation per sentence: a tap in the same sentence waits for
    # this one's and finds it cached.
    async with locks.hold(s_key):
        sentence_ru = await cached_sentence(session_factory, s_key)
        try:
            answer = await _ask_model(client, breaker, model, target, sentence_ru is None, usage)
        except CircuitOpenError:
            raise  # refused before any call went out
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
    puhekieli = answer["puhekieli"] or None
    flag = _book_text_in_flight.set(True)
    try:
        resolved, extra = await resolve_note_lemma(
            client,
            breaker,
            model,
            answer["lemma"],
            answer["pos"],
            None if puhekieli else target.surface,
            sentence,
            datetime.now(UTC),
        )
    finally:
        _book_text_in_flight.reset(flag)
    if extra is not None:
        usage.input += extra.input_tokens
        usage.output += extra.output_tokens
        if warmup is not None:
            warmup.touch()
    return {
        "lemma": resolved.lemma,
        "pos": answer["pos"],
        "in_dictionary": resolved.in_dictionary,
        "form_ru": answer["form_ru"],
        "translation_ru": answer["translation_ru"],
        "sentence_ru": sentence_ru,
        "puhekieli": puhekieli,
    }, sentence_cached


async def lookup_fi(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    locks: KeyedLocks,
    target: Target,
    warmup: Warmup | None = None,
    *,
    usage: Usage | None = None,
) -> dict:
    """reader.lookup.lookup for a word of a Finnish text: the same answer,
    sentence_ru the model's translation of the sentence."""
    key = fi_lookup_key(model, target)
    started = time.monotonic()
    tokens = Usage()
    sentence_cached = False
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
    if usage is not None:
        usage.input += tokens.input
        usage.output += tokens.output
    logger.info(
        "event=reader.lookup_fi user_id=%s chapter_id=%s paragraph=%d token=%d cached=%s "
        "sentence_cached=%s input_tokens=%d output_tokens=%d in_dictionary=%s "
        "fst_flagged=%s duration_ms=%d",
        user_id_var.get(),
        target.chapter_id,
        target.paragraph,
        target.token,
        cached is not None,
        sentence_cached,
        tokens.input,
        tokens.output,
        result["in_dictionary"],
        target.fst_flagged,
        (time.monotonic() - started) * 1000,
    )
    return {
        "surface": target.surface,
        "lemma": result["lemma"],
        "pos": result["pos"],
        "in_dictionary": result["in_dictionary"],
        "fst_flagged": target.fst_flagged,
        "form_ru": result["form_ru"],
        "translation_ru": result["translation_ru"],
        "sentence_ru": result["sentence_ru"],
        "puhekieli": result["puhekieli"],
        "cached": cached is not None,
    }
