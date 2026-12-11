"""Photos of Finnish text (plan 2026-11-20-kirjakaveri-reader, "П11", Т3):
pages read by an OpenAI model that takes images, stored as one text through
texts_core.create_text - the same text a Finnish message becomes. No
aiogram here: the bot (bot/photos.py) downloads the images and answers.

- One call per page, pages in order; strict schema {language, paragraphs,
  quality}. The model copies the page word for word - nothing corrected
  or translated - joins words hyphenated across lines and drops running
  heads and page numbers.
- Pages are joined by code, not by the model: a page whose last paragraph
  does not end a sentence, followed by a page starting with a small letter,
  continues that paragraph (a word hyphenated across the pages loses its
  hyphen).
- A page that is not Finnish or cannot be read stops the whole album:
  nothing is stored. So does a page that fails twice (one retry): half a
  text is worse than none.
- Its own CallBreaker (bot/main.py): the bot's rate window and a daily cap
  in pages. An album that does not fit into what is left of the day is
  refused before its first page - the cap cannot be crossed by an album.
  A retry is a call like any other and counts.
- The image lives in memory only for the call. The log carries counts,
  sizes, tokens and outcomes - never the text, the title or a file id.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import openai
from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kielikaveri import texts_core
from kielikaveri.db.models import BookChapter
from kielikaveri.llm.breaker import BudgetExceededError, CallBreaker
from kielikaveri.logging_context import user_id_var
from kielikaveri.translate.fst_check import words

logger = logging.getLogger(__name__)

FINNISH = "fi"
OTHER = "other"
UNREADABLE = "unreadable"
POOR = "poor"

# Telegram's own album limit.
MAX_PAGES = 10
# "high": the page fits 2048 px and 2 500 patches - ~2 900 input tokens a
# phone photo, enough for book print. "original" grows with the photo.
DETAIL = "high"
# Above this share of words the FST does not know, the answer says the
# text is worth checking.
UNCERTAIN_SHARE = 0.10
# A sentence ends with one of these, maybe followed by a closing quote or
# bracket.
_SENTENCE_END = ".!?…:;"
_CLOSERS = "\"'»”’)]"
# A paragraph cut after these goes on whatever letter the next page starts
# with: "…Utsjoella, Inarissa," + "Enontekiöllä …" (a name) is one sentence.
_CONTINUES = ",-\u00ad"
# A sentence end glued to the next sentence when the model joined two
# lines: "Lapissa.Saamelaisalueilla". A word on both sides, not a digit.
_GLUED = re.compile(r"([^\W\d_])([.!?…])([^\W\d_])")

SCHEMA_NAME = "photo_text"
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["language", "paragraphs", "quality"],
    "properties": {
        "language": {"type": "string", "enum": [FINNISH, OTHER, UNREADABLE]},
        "paragraphs": {"type": "array", "items": {"type": "string"}},
        "quality": {"type": "string", "enum": ["ok", POOR]},
    },
}
INSTRUCTIONS = """\
Тебе присылают фото одной страницы текста. Перепиши текст страницы.

- Дословно: ничего не исправляй, не переводи, не пересказывай и не дописывай. \
Опечатки и странные слова оставь как есть.
- Абзацы - как на странице: один элемент paragraphs - один абзац. Строки внутри \
абзаца соедини пробелом; слово, перенесённое со строки на строку через дефис, \
склей без дефиса (настоящий дефис в слове, например linja-auto, оставь).
- Заголовок на странице - отдельный абзац.
- Колонтитулы, номера страниц, подписи к картинкам и надписи вне основного текста \
выброси.
- Если страница начинается с середины предложения или кончается на середине, \
оставь как есть: страницы склеивает код.
- language: "fi" - основной текст на финском; "other" - на другом языке; \
"unreadable" - текста нет или его нельзя прочитать. Если не "fi", paragraphs - пустой.
- quality: "poor" - если часть слов ты угадывал (размыто, обрезано, блики), \
иначе "ok".
"""

PageProgress = Callable[[int, int], Awaitable[None]]


class NotFinnishError(Exception):
    """A page in another language or unreadable: nothing is stored."""

    def __init__(self, reason: str, page: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.page = page


class PageFailedError(Exception):
    """A page that failed twice (OpenAI, a timeout, a broken answer)."""

    def __init__(self, page: int) -> None:
        super().__init__(f"page {page}")
        self.page = page


@dataclass(frozen=True)
class Image:
    data: bytes
    mime: str = "image/jpeg"


@dataclass
class Usage:
    input: int = 0
    output: int = 0
    calls: int = 0


@dataclass(frozen=True)
class Page:
    language: str
    paragraphs: list[str]
    poor: bool


@dataclass(frozen=True)
class Saved:
    """What the bot answers with: the Text JSON, whether it was stored
    already, and whether it is worth checking."""

    text: dict
    duplicate: bool
    uncertain: bool
    pages: int
    usage: Usage = field(default_factory=Usage)


# --- one page ------------------------------------------------------------------------


def _request(image: Image) -> list[dict]:
    url = f"data:{image.mime};base64,{base64.b64encode(image.data).decode('ascii')}"
    return [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Страница:"},
                {"type": "input_image", "image_url": url, "detail": DETAIL},
            ],
        }
    ]


def _unglue(match: re.Match) -> str:
    before, mark, after = match.groups()
    # Only a small letter, then a capital: "U.S.A", "kela.fi", "klo 12.30"
    # stay as they are.
    if before.islower() and after.isupper():
        return f"{before}{mark} {after}"
    return match.group(0)


def _clean(paragraph: object) -> str:
    return _GLUED.sub(_unglue, " ".join(str(paragraph).split()))


def parse_page(raw: str) -> Page:
    """The model's answer; ValueError if it is not the schema's."""
    answer = json.loads(raw)
    language = answer["language"]
    if language not in (FINNISH, OTHER, UNREADABLE):
        raise ValueError("language")
    paragraphs = [p for p in (_clean(p) for p in answer["paragraphs"]) if p]
    if language == FINNISH and not any(words(p) for p in paragraphs):
        # "Finnish" with no words in it is nothing to read.
        language = UNREADABLE
    return Page(language, paragraphs if language == FINNISH else [], answer["quality"] == POOR)


async def read_page(
    client: AsyncOpenAI, breaker: CallBreaker, model: str, image: Image, usage: Usage
) -> Page:
    """One call for one page. Raises the breaker's errors, OpenAI's, a
    timeout and ValueError/KeyError for an answer off the schema."""
    breaker.check(datetime.now(UTC))
    usage.calls += 1
    response = await client.responses.create(
        model=model,
        instructions=INSTRUCTIONS,
        input=_request(image),
        text={
            "format": {"type": "json_schema", "name": SCHEMA_NAME, "schema": SCHEMA, "strict": True}
        },
    )
    usage.input += response.usage.input_tokens
    usage.output += response.usage.output_tokens
    return parse_page((response.output_text or "").strip())


# Worth one more try; the breaker's errors are not.
_RETRIED = (openai.APIError, asyncio.TimeoutError, ValueError, KeyError, TypeError)


async def _read_with_retry(
    client: AsyncOpenAI, breaker: CallBreaker, model: str, image: Image, number: int, usage: Usage
) -> Page:
    for attempt in (1, 2):
        try:
            return await read_page(client, breaker, model, image, usage)
        except _RETRIED as exc:
            # The class only: an API error's message can quote the request.
            logger.warning(
                "event=ocr.page_failed page=%d attempt=%d error=%s",
                number,
                attempt,
                type(exc).__name__,
            )
    raise PageFailedError(number)


# --- pages into one text -------------------------------------------------------------


def _ends_sentence(paragraph: str) -> bool:
    tail = paragraph.rstrip(_CLOSERS + " ")
    return bool(tail) and tail[-1] in _SENTENCE_END


def _goes_on(last: str, head: str) -> bool:
    if _ends_sentence(last):
        return False
    return head[:1].islower() or last.endswith(tuple(_CONTINUES))


def join_pages(pages: list[list[str]]) -> list[str]:
    """The pages' paragraphs in order; a paragraph cut by the page break is
    one: no sentence end and the next page starting with a small letter, or
    a comma or hyphen at the end whatever the next letter (a name)."""
    joined: list[str] = []
    for paragraphs in pages:
        rest = list(paragraphs)
        if joined and rest and _goes_on(joined[-1], rest[0]):
            head = rest.pop(0)
            last = joined[-1]
            if not (last.endswith(("-", "\u00ad")) and last[-2:-1].isalpha()):
                joined[-1] = f"{last} {head}"
            elif head[:1].islower():
                # "kä-" + "veli": a word broken by the page.
                joined[-1] = last[:-1] + head
            else:
                # "Pohjois-" + "Suomi": the hyphen is the word's own.
                joined[-1] = f"{last[:-1]}-{head}"
        joined.extend(rest)
    return joined


# --- the whole album -----------------------------------------------------------------


async def recognize(
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    images: list[Image],
    usage: Usage,
    on_page: PageProgress | None = None,
) -> tuple[list[str], bool]:
    """(paragraphs, any page poor) of the pages in order.

    Raises BudgetExceededError before any call if the album does not fit
    into the day; NotFinnishError or PageFailedError at the first such
    page (the pages after it are not read)."""
    if not images:
        raise ValueError("no pages")
    left = breaker.daily_left(datetime.now(UTC))
    if left is not None and left < len(images):
        logger.warning("event=ocr.daily_cap pages=%d left=%d", len(images), left)
        raise BudgetExceededError(f"{len(images)} pages, {left} left today")
    pages: list[list[str]] = []
    poor = False
    for number, image in enumerate(images, 1):
        if on_page is not None:
            await on_page(number, len(images))
        page = await _read_with_retry(client, breaker, model, image, number, usage)
        logger.info(
            "event=ocr.page page=%d bytes=%d language=%s paragraphs=%d poor=%s",
            number,
            len(image.data),
            page.language,
            len(page.paragraphs),
            page.poor,
        )
        if page.language != FINNISH:
            raise NotFinnishError(page.language, number)
        pages.append(page.paragraphs)
        poor = poor or page.poor
    return join_pages(pages), poor


async def flagged_share(
    session_factory: async_sessionmaker[AsyncSession], text_id: str, paragraphs: list[str]
) -> float:
    """Share of the text's words with ⚠️ (the fst_flags create_text stored)."""
    async with session_factory() as session:
        stored = await session.scalars(
            select(BookChapter.fst_flags).where(BookChapter.book_id == text_id)
        )
        flagged = sum(len(found) for flags in stored for found in (flags or {}).values())
    total = sum(len(words(p)) for p in paragraphs)
    return flagged / total if total else 0.0


async def photo_text(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    user_id: int,
    images: list[Image],
    *,
    make_title: texts_core.TitleMaker | None = None,
    on_page: PageProgress | None = None,
) -> Saved:
    """The album read and stored as one text in "📥 Входящие".

    Raises what recognize raises and texts_core.BadInputError (too_long);
    nothing is stored then."""
    usage = Usage()
    started = time.monotonic()
    outcome = "error"
    try:
        paragraphs, poor = await recognize(client, breaker, model, images, usage, on_page)
        body, duplicate = await texts_core.create_text(
            session_factory, user_id, "\n".join(paragraphs), make_title=make_title
        )
        share = await flagged_share(session_factory, body["id"], paragraphs)
        outcome = "duplicate" if duplicate else "saved"
    except NotFinnishError as error:
        outcome = error.reason
        raise
    finally:
        logger.info(
            "event=ocr.done user_id=%s outcome=%s pages=%d calls=%d input_tokens=%d "
            "output_tokens=%d "
            "duration_ms=%d",
            user_id_var.get(),
            outcome,
            len(images),
            usage.calls,
            usage.input,
            usage.output,
            (time.monotonic() - started) * 1000,
        )
    logger.info(
        "event=ocr.saved text_id=%s paragraphs=%d flagged_share=%.2f poor=%s",
        body["id"],
        len(paragraphs),
        share,
        poor,
    )
    return Saved(body, duplicate, poor or share > UNCERTAIN_SHARE, len(images), usage)
