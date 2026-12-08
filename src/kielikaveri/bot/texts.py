"""Any text sent to the bot (plan 2026-11-20-kirjakaveri-reader, "П11", Т2).

The language is told without a model (lang_detect.message_lang):
- Finnish, more than SHORT_MAX_WORDS words: a text in "📥 Входящие"
  (texts_core.create_text - the model's title or the first words), answered
  with a web_app button on ?screen=text&id=…; the same text again is
  answered with the one already stored;
- Finnish, up to SHORT_MAX_WORDS words: a breakdown in the chat - one word
  as the reader's tap explains it (fi_lookup's prompt), two to five as the
  reader's phrase (fi_phrase's prompt, phrase.finish), the message itself
  the context. Lemmas are the FST's (ingest.resolve_note_lemma,
  phrase.finish): nothing invented. ➕ saves into the deck "Общая";
- anything else in Latin letters ("en"): "Перевести как текст?" - yes
  stores it as a book (source_lang "en", "📚 Книги", as a .txt in English
  is) and queues its chapter for the translator;
- Russian: still bot/add.py's chat_message until Т4 brings instructions
  (the plan's transition period). It never becomes a text.

A breakdown's ➕ buttons and the English text waiting for its answer are
kept in this process's memory (PendingStore), not in FSM data: a tap on
📱 or /start clears the state, and the buttons must outlive that. After a
restart the buttons say the message is stale.

OpenAI: the bot's own client and breaker, as /add's (no daily cap - the
bot's calls are made by hand). Without a key a breakdown says so; a text is
still saved, named by its first words.

The user's text is never logged: lines carry counts, ids and outcomes only,
and the whole path runs with the reader's RedactBookText on (the shared
ingest, morphology and cards_save lines quote words).
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime

import openai
from aiogram import F, Router
from aiogram.filters import StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from openai import AsyncOpenAI
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from finn_cards.morphology import pos_set_for_lemma
from kielikaveri import texts_core
from kielikaveri.bot.add import AddStates, chat_message
from kielikaveri.bot.handlers import SEND_TEXT_HINT, _web_app_markup, with_query_param
from kielikaveri.cards_save import DedupState, SaveOutcome, SaveStatus, Usage, save_candidate
from kielikaveri.config import Settings
from kielikaveri.db.books import chapter_by_number, find_book, queue_chapter, store_book, text_hash
from kielikaveri.db.decks import get_or_create_common_deck
from kielikaveri.db.folders import BOOKS_NAME, INBOX_NAME
from kielikaveri.db.models import BOOK_KIND, BookChapter, Folder, NoteKind
from kielikaveri.ingest import SURFACE_FIELD, existing_note_keys, resolve_note_lemma
from kielikaveri.lang_detect import FINNISH, OTHER, RUSSIAN, SHORT_WORDS, message_lang
from kielikaveri.llm.breaker import CallBreaker, CircuitOpenError
from kielikaveri.llm.client import make_client
from kielikaveri.reader import fi_lookup, fi_phrase
from kielikaveri.reader.lookup import (
    MARK_CLOSE,
    MARK_OPEN,
    KeyedLocks,
    LookupFailedError,
    Target,
    _book_text_in_flight,
)
from kielikaveri.reader.phrase import ORIGIN as PHRASE_ORIGIN
from kielikaveri.reader.phrase import PhraseTarget, finish, marked_lemmas
from kielikaveri.reader.sentences import word_span
from kielikaveri.translate.chapters import MAX_CHAPTERS, split_book
from kielikaveri.translate.fst_check import unknown_words, words
from kielikaveri.translate.worker import Translator

logger = logging.getLogger(__name__)

router = Router(name="texts")

# Up to this many words a Finnish message is explained in the chat; more
# is a text (the plan's "~5 words", the reader's phrase limit too).
SHORT_MAX_WORDS = SHORT_WORDS
# Telegram's callback_data cap is 64 bytes: "chatadd:" + 12 + ":" + index.
_KEY_CHARS = 12
_LABEL_CHARS = 32

SAVED_TEXT = "📄 Сохранила «{title}» во Входящие"
DUPLICATE_TEXT = "Этот текст уже сохранён: «{title}»"
OPEN_TEXT_BUTTON = "📄 Открыть текст"
TOO_LONG_TEXT = "Текст слишком длинный: беру тексты до {limit} знаков. Пришли его частями."
EMPTY_TEXT = "Не нашла в тексте ни одного слова."
NO_WORDS_TEXT = f"Не нашла в сообщении слов. {SEND_TEXT_HINT}"
NO_OPENAI_TEXT = "Разобрать не могу - не настроен OpenAI."
BREAKER_TEXT = (
    "Слишком много обращений к OpenAI подряд - похоже на баг, я остановилась. Попробуй позже."
)
OPENAI_DOWN_TEXT = (
    "OpenAI сейчас недоступен - попробуй позже. "
    "Учить карточки (📱 Приложение → 📚 Учить) при этом можно как обычно."
)
NOT_IN_DICTIONARY_HINT = "⚠️ - не нашла в словаре, проверь написание."
STALE_TEXT = "Это сообщение уже неактуально - пришли текст ещё раз."
SHORT_ENGLISH_TEXT = (
    "Похоже на английский. Короткие сообщения разбираю только на финском; "
    "английский текст длиннее 5 слов могу перевести на финский как текст."
)
TRANSLATE_QUESTION = (
    "Это не финский. Перевести как текст? Переведу на финский, читать - "
    "в 📱 Приложение → 📄 Тексты, папка «📚 Книги»."
)
TRANSLATE_STARTED = (
    "Перевожу как книгу: «{title}», глав - {chapters}, папка «{folder}». "
    "Напишу, когда будет готово."
)
TRANSLATE_EXISTS = "Этот текст уже есть: «{title}», папка «{folder}»."
TRANSLATE_TOO_MANY_CHAPTERS = (
    "В тексте получилось глав - {count}, это слишком много: беру до {limit} глав."
)
TRANSLATE_DECLINED = "Хорошо, не перевожу."


# --- memory of the buttons -------------------------------------------------------------


class PendingStore:
    """What a message's buttons act on, by a short key, for its user only.
    Bounded: the oldest entries go first."""

    def __init__(self, size: int = 200) -> None:
        self._size = size
        self._items: OrderedDict[str, tuple[int, object]] = OrderedDict()

    def put(self, user_id: int, value: object) -> str:
        key = uuid.uuid4().hex[:_KEY_CHARS]
        self._items[key] = (user_id, value)
        while len(self._items) > self._size:
            self._items.popitem(last=False)
        return key

    def get(self, user_id: int, key: str) -> object | None:
        item = self._items.get(key)
        return item[1] if item is not None and item[0] == user_id else None

    def pop(self, user_id: int, key: str) -> object | None:
        value = self.get(user_id, key)
        if value is not None:
            del self._items[key]
        return value

    def __len__(self) -> int:
        return len(self._items)


PENDING = PendingStore()
# ➕ into "Общая": one at a time per user, so two taps make one deck.
_COMMON_DECK_LOCKS = KeyedLocks()


# --- the message -----------------------------------------------------------------------


# Registered after the core and books routers, before add.py's: every menu
# text and command is matched above. Not while add.py waits for an answer
# (a deck's name, a reply to its clarifying question): that goes to it.
@router.message(F.text & ~F.text.startswith("/"), StateFilter(None, AddStates.choosing_deck))
async def text_message(
    message: Message,
    state: FSMContext,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    breaker: CallBreaker,
) -> None:
    text = (message.text or "").strip()
    if not text:
        return
    lang = await asyncio.to_thread(message_lang, text)
    count = len(words(text))
    logger.info("event=texts.message lang=%s words=%d", lang, count)
    if lang == RUSSIAN:
        # The transition period (П11): Russian is an instruction, and until
        # Т4 the old conversational /add answers it.
        await chat_message(message, state, session_factory, settings, breaker)
        return
    if lang is None:
        await message.answer(NO_WORDS_TEXT)
        return
    if lang == FINNISH and count <= SHORT_MAX_WORDS:
        await _explain_in_chat(message, settings, breaker, text)
    elif lang == FINNISH:
        await save_text(message, session_factory, settings, breaker, text)
    elif count <= SHORT_MAX_WORDS:
        # Plainly English and short: neither a breakdown nor a book.
        await message.answer(SHORT_ENGLISH_TEXT)
    else:
        await _offer_translation(message, text)


# --- a Finnish text --------------------------------------------------------------------


def _open_text_markup(settings: Settings, text_id: str) -> InlineKeyboardMarkup | None:
    if not settings.reader_url:
        return None
    url = with_query_param(settings.reader_url, "screen", "text")
    return _web_app_markup(OPEN_TEXT_BUTTON, with_query_param(url, "id", text_id))


async def save_text(
    message: Message,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    breaker: CallBreaker,
    text: str,
) -> None:
    """`text` stored as a Finnish text in "📥 Входящие" and the answer with
    its button. Shared with a .txt in Finnish (bot/books.py)."""
    maker = None
    if settings.openai_api_key:
        client = make_client(settings.openai_api_key, settings.openai_timeout_seconds)
        maker = texts_core.title_maker(client, breaker, settings.openai_text_model)
    flag = _book_text_in_flight.set(True)
    try:
        body, duplicate = await texts_core.create_text(
            session_factory, message.from_user.id, text, make_title=maker
        )
    except texts_core.BadInputError as error:
        logger.info("event=texts.refused reason=%s", error.reason)
        if error.reason == "too_long":
            await message.answer(
                TOO_LONG_TEXT.format(limit=f"{texts_core.MAX_TEXT_CHARS:,}".replace(",", " "))
            )
        else:
            await message.answer(EMPTY_TEXT)
        return
    finally:
        _book_text_in_flight.reset(flag)
    reply = (DUPLICATE_TEXT if duplicate else SAVED_TEXT).format(title=body["title"])
    await message.answer(reply, reply_markup=_open_text_markup(settings, body["id"]))


# --- a Finnish word or phrase ----------------------------------------------------------


@dataclass(frozen=True)
class _Plus:
    """One ➕ of a breakdown: a ready candidate, or (candidate None) the
    word at `index` of the message, looked up on the tap."""

    label: str
    candidate: dict | None
    index: int = 0
    origin: str = "text"
    # A phrase word's lemma as the breakdown shows it (phrase.finish, the
    # FST's): the card keeps it, whatever the tap's lookup answers.
    lemma: str | None = None


@dataclass(frozen=True)
class _Breakdown:
    text: str
    reply: str
    pluses: list[_Plus]


def _marked(text: str, span: tuple[int, int]) -> str:
    a, b = span
    return text[:a] + MARK_OPEN + text[a:b] + MARK_CLOSE + text[b:]


def _label(value: str) -> str:
    value = " ".join(value.split())
    return value if len(value) <= _LABEL_CHARS else value[: _LABEL_CHARS - 1] + "…"


async def _explain_word(
    client: AsyncOpenAI, breaker: CallBreaker, model: str, text: str, index: int, usage: Usage
) -> dict:
    """The word at `index` of the message, as the reader's tap in a Finnish
    text explains it (the message is its paragraph and sentence), its
    lemma the FST's."""
    span = word_span(text, index)
    assert span is not None  # index comes from words(text)
    surface = text[span[0] : span[1]]
    target = Target(
        chapter_id="chat",
        paragraph=0,
        token=index,
        surface=surface,
        marked_sentence=_marked(text, span),
        source_paragraph=text,
        source_sentences=[],
        fst_flagged=bool(unknown_words(surface)),
    )
    answer = await fi_lookup._ask_model(client, breaker, model, target, False, usage)
    puhekieli = answer["puhekieli"] or None
    # A colloquial spelling says nothing to the FST: the literary lemma
    # alone is resolved then, as in the reader.
    resolved, extra = await resolve_note_lemma(
        client,
        breaker,
        model,
        answer["lemma"],
        answer["pos"],
        None if puhekieli else surface,
        text,
        datetime.now(UTC),
    )
    usage.add(extra)
    return {
        "surface": surface,
        "lemma": resolved.lemma,
        "pos": answer["pos"],
        "in_dictionary": resolved.in_dictionary,
        "form_ru": " ".join(str(answer["form_ru"]).split()),
        "translation_ru": " ".join(str(answer["translation_ru"]).split()),
        "puhekieli": puhekieli,
    }


def _with_lemma(word: dict, lemma: str) -> dict:
    """The looked-up word under the lemma its button shows. The part of
    speech follows the lemma when the FST gives it only another one, so the
    save's own lemma check (resolve_note_lemma: a lemma of the surface and
    of the pos) keeps it."""
    if word["lemma"] == lemma:
        return word
    pos = word["pos"]
    allowed = pos_set_for_lemma(lemma)
    if pos not in allowed and len(allowed) == 1:
        pos = next(iter(allowed))
    return {**word, "lemma": lemma, "pos": pos}


def _word_candidate(word: dict, text: str) -> dict:
    candidate = {
        "kind": "word",
        "lemma": word["lemma"],
        "pos": word["pos"],
        "translation_ru": word["translation_ru"],
        "example_fi": text,
        "example_ru": word["translation_ru"],
    }
    if word["puhekieli"]:
        candidate["meta"] = {"puhekieli": word["puhekieli"]}
    else:
        candidate[SURFACE_FIELD] = word["surface"]
    return candidate


async def _one_word(
    client: AsyncOpenAI, breaker: CallBreaker, model: str, text: str, usage: Usage
) -> _Breakdown:
    word = await _explain_word(client, breaker, model, text, 0, usage)
    head = word["lemma"]
    if word["surface"].lower() != word["lemma"].lower():
        head = f"{word['surface']} - {word['lemma']}"
    lines = [f"🇫🇮 {head}" + ("" if word["in_dictionary"] else " ⚠️")]
    if word["form_ru"]:
        lines.append(f"Форма: {word['form_ru']}")
    if word["puhekieli"]:
        lines.append("Разговорная форма.")
    lines.append(f"Перевод: {word['translation_ru']}")
    if not word["in_dictionary"]:
        lines.append(NOT_IN_DICTIONARY_HINT)
    plus = _Plus(_label(word["lemma"]), _word_candidate(word, text))
    return _Breakdown(text, "\n".join(lines), [plus])


async def _phrase(
    client: AsyncOpenAI, breaker: CallBreaker, model: str, text: str, usage: Usage
) -> _Breakdown:
    """Two to five words: the reader's phrase breakdown of the message, as
    if they were selected in a text of this one sentence."""
    found = words(text)
    first, last = word_span(text, 0), word_span(text, len(found) - 1)
    assert first is not None and last is not None
    target = PhraseTarget(
        chapter_id="chat",
        paragraph=0,
        start=0,
        end=len(found) - 1,
        surface=text[first[0] : last[1]],
        sentence=text,
        span=(first[0], last[1]),
        source_paragraph=text,
        source_sentences=[],
        words=tuple(found),
        sentence_words=tuple(found),
        sentence_first=0,
    )
    # The model picks each word's lemma from the FST's (10.9).
    fst_lemmas = await asyncio.to_thread(marked_lemmas, target)
    answer = await fi_phrase._ask_model(client, breaker, model, target, True, usage, fst_lemmas)
    # The FST's lemmas, the text's own spelling of a free combination.
    shown = await asyncio.to_thread(finish, target, answer)

    head = f"🇫🇮 {shown['phrase_fi']} - {shown['translation_ru']}"
    lines = [head + (" ⚠️" if shown["unknown_words"] else "")]
    if shown["is_idiom"]:
        lines.append("Устойчивое выражение.")
    if shown["sentence_ru"] and shown["sentence_ru"] != shown["translation_ru"]:
        lines.append(f"Перевод: {shown['sentence_ru']}")
    if shown["note_ru"]:
        lines.append(shown["note_ru"])
    lines.append("")
    for word in shown["words"]:
        parts = [part for part in (word["form_ru"], word["translation_ru"]) if part]
        lines.append(
            f"• {word['surface']} - {word['lemma']}" + (f": {', '.join(parts)}" if parts else "")
        )
    if shown["unknown_words"]:
        lines.append(NOT_IN_DICTIONARY_HINT)

    pluses = [
        _Plus(
            _label(shown["phrase_fi"]),
            {
                "kind": NoteKind.pattern.value,
                "lemma": shown["phrase_fi"],
                "translation_ru": shown["translation_ru"],
                "example_fi": text,
                "example_ru": shown["sentence_ru"] or shown["translation_ru"],
                "meta": {
                    "surface": target.surface,
                    "phrase_span": list(target.span),
                    "is_idiom": shown["is_idiom"],
                    "words": shown["words"],
                    "note_ru": shown["note_ru"],
                },
            },
            origin=PHRASE_ORIGIN,
        )
    ]
    labels = {pluses[0].label}
    for index, word in enumerate(shown["words"]):
        # "kuvi / kuva": the FST left a choice - the tap's lookup makes it.
        chosen = None if " / " in word["lemma"] else word["lemma"]
        label = _label(chosen or word["surface"])
        if label not in labels:
            labels.add(label)
            pluses.append(_Plus(label, None, index=index, lemma=chosen))
    return _Breakdown(text, "\n".join(lines), pluses)


def _plus_keyboard(key: str, pluses: list[_Plus]) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text=f"➕ {plus.label}", callback_data=f"chatadd:{key}:{i}")]
            for i, plus in enumerate(pluses)
        ]
    )


async def _explain_in_chat(
    message: Message, settings: Settings, breaker: CallBreaker, text: str
) -> None:
    if not settings.openai_api_key:
        await message.answer(NO_OPENAI_TEXT)
        return
    client = make_client(settings.openai_api_key, settings.openai_timeout_seconds)
    model = settings.openai_text_model
    count = len(words(text))
    usage = Usage()
    started = time.monotonic()
    flag = _book_text_in_flight.set(True)
    try:
        explain = _one_word if count == 1 else _phrase
        breakdown = await explain(client, breaker, model, text, usage)
    except CircuitOpenError:
        logger.warning("event=texts.explain_failed words=%d error=breaker", count)
        await message.answer(BREAKER_TEXT)
        return
    except (openai.APIError, LookupFailedError) as exc:
        # The class only: an API error's message can quote the request.
        logger.warning("event=texts.explain_failed words=%d error=%s", count, type(exc).__name__)
        await message.answer(OPENAI_DOWN_TEXT)
        return
    finally:
        _book_text_in_flight.reset(flag)
    key = PENDING.put(message.from_user.id, breakdown)
    logger.info(
        "event=texts.explain words=%d pluses=%d input_tokens=%d output_tokens=%d duration_ms=%d",
        count,
        len(breakdown.pluses),
        usage.input,
        usage.output,
        (time.monotonic() - started) * 1000,
    )
    await message.answer(breakdown.reply, reply_markup=_plus_keyboard(key, breakdown.pluses))


async def _save_in_common(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    user_id: int,
    candidate: dict,
    context: str,
    origin: str,
) -> tuple[SaveOutcome, str]:
    async with _COMMON_DECK_LOCKS.hold(f"common/{user_id}"):
        async with session_factory() as session:
            deck = await get_or_create_common_deck(session, user_id)
            await session.commit()
            deck_id, name = deck.id, deck.name
            dedup = DedupState(await existing_note_keys(session, user_id, deck_id=deck_id))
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
            context=context,
            origin=origin,
        )
    return outcome, name


@router.callback_query(F.data.startswith("chatadd:"))
async def add_from_chat(
    callback: CallbackQuery,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    breaker: CallBreaker,
) -> None:
    _, key, raw_index = (callback.data.split(":", 2) + ["", ""])[:3]
    user_id = callback.from_user.id
    breakdown = PENDING.get(user_id, key)
    index = int(raw_index) if raw_index.isdigit() else -1
    if not isinstance(breakdown, _Breakdown) or not 0 <= index < len(breakdown.pluses):
        await callback.answer(STALE_TEXT, show_alert=True)
        return
    if not settings.openai_api_key:
        await callback.answer(NO_OPENAI_TEXT, show_alert=True)
        return
    await callback.answer()
    plus = breakdown.pluses[index]
    client = make_client(settings.openai_api_key, settings.openai_timeout_seconds)
    model = settings.openai_text_model
    usage = Usage()
    started = time.monotonic()
    status = "error"
    flag = _book_text_in_flight.set(True)
    try:
        candidate = plus.candidate
        in_dictionary = True
        if candidate is None:
            word = await _explain_word(client, breaker, model, breakdown.text, plus.index, usage)
            if plus.lemma is not None:
                word = _with_lemma(word, plus.lemma)
            candidate = _word_candidate(word, breakdown.text)
            in_dictionary = word["in_dictionary"]
        outcome, deck = await _save_in_common(
            session_factory, client, breaker, model, user_id, candidate, breakdown.text, plus.origin
        )
        status = outcome.status.value
    except CircuitOpenError:
        await callback.message.answer(BREAKER_TEXT)
        return
    except (openai.APIError, LookupFailedError) as exc:
        logger.warning("event=texts.chat_card_failed error=%s", type(exc).__name__)
        await callback.message.answer(OPENAI_DOWN_TEXT)
        return
    finally:
        _book_text_in_flight.reset(flag)
        logger.info(
            "event=texts.chat_card status=%s input_tokens=%d output_tokens=%d duration_ms=%d",
            status,
            usage.input,
            usage.output,
            (time.monotonic() - started) * 1000,
        )
    if outcome.status is SaveStatus.saved:
        dictionary = outcome.in_dictionary and in_dictionary
        reply = f"➕ «{outcome.lemma}» - в колоде «{deck}»." + ("" if dictionary else " ⚠️")
    elif outcome.status is SaveStatus.duplicate:
        reply = f"«{outcome.lemma}» уже есть в колоде «{deck}»."
    else:
        reply = f"Не удалось сохранить «{outcome.lemma}» - {outcome.reason}."
    await callback.message.answer(reply)


# --- not Finnish -----------------------------------------------------------------------


async def _offer_translation(message: Message, text: str) -> None:
    key = PENDING.put(message.from_user.id, text)
    await message.answer(
        TRANSLATE_QUESTION,
        reply_markup=InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="✅ Да, перевести", callback_data=f"entext:yes:{key}"
                    ),
                    InlineKeyboardButton(text="❌ Нет", callback_data=f"entext:no:{key}"),
                ]
            ]
        ),
    )


@router.callback_query(F.data.startswith("entext:no:"))
async def translation_declined(callback: CallbackQuery) -> None:
    PENDING.pop(callback.from_user.id, callback.data.removeprefix("entext:no:"))
    await callback.answer()
    await callback.message.answer(TRANSLATE_DECLINED)


@router.callback_query(F.data.startswith("entext:yes:"))
async def translation_confirmed(
    callback: CallbackQuery,
    session_factory: async_sessionmaker[AsyncSession],
    translator: Translator,
) -> None:
    """The text becomes a book, as a .txt in English does (bot/books.py),
    and its chapter is queued at once: the answer was given already."""
    user_id = callback.from_user.id
    # Taken out before anything yields: a double tap finds nothing.
    text = PENDING.pop(user_id, callback.data.removeprefix("entext:yes:"))
    if not isinstance(text, str):
        await callback.answer(STALE_TEXT, show_alert=True)
        return
    source_hash = text_hash(text)
    parsed = split_book(text)
    if len(parsed.chapters) > MAX_CHAPTERS:
        # As a .txt is refused (bot/books.py); a message hardly gets here.
        await callback.answer()
        await callback.message.answer(
            TRANSLATE_TOO_MANY_CHAPTERS.format(count=len(parsed.chapters), limit=MAX_CHAPTERS)
        )
        return
    await callback.answer()
    async with session_factory() as session:
        book = await find_book(session, user_id, source_hash)
        if book is None:
            try:
                book = await store_book(
                    session,
                    user_id,
                    texts_core.fallback_title(texts_core.split_paragraphs(text)),
                    text,
                    parsed,
                    source_lang=OTHER,
                    source_hash=source_hash,
                )
                await session.commit()
            except IntegrityError:
                # The same text confirmed twice at once from two messages.
                await session.rollback()
                book = await find_book(session, user_id, source_hash)
                if book is None:
                    raise
        first = await chapter_by_number(session, book.id, 1)
        # Conditional: only a pending chapter of a translatable book.
        queued = first is not None and await queue_chapter(session, first.id)
        await session.commit()
        title, book_id = book.title, book.id
        # Wherever it lies now and of whatever kind: it may have been moved,
        # or be a text (find_book takes any record of the user's).
        folder = await session.get(Folder, book.folder_id) if book.folder_id else None
        if folder is not None:
            folder_name = folder.name
        else:
            folder_name = BOOKS_NAME if book.kind == BOOK_KIND else INBOX_NAME
        chapters = await session.scalar(
            select(func.count()).select_from(BookChapter).where(BookChapter.book_id == book_id)
        )
    logger.info("event=texts.translate book_id=%s queued=%s", book_id, queued)
    if not queued:
        await callback.message.answer(TRANSLATE_EXISTS.format(title=title, folder=folder_name))
        return
    translator.wake()
    await callback.message.answer(
        TRANSLATE_STARTED.format(title=title, chapters=chapters, folder=folder_name)
    )
