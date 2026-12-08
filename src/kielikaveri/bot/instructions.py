"""Russian messages to the bot (plan 2026-11-20-kirjakaveri-reader, "П11",
Т4): an instruction, never a text. The model's part and the operations on
texts are instructions.py and texts_core; this is the chat.

Any Cyrillic at all makes a message Russian (lang_detect.has_cyrillic, the
rule bot/texts.py's message_lang has), so this router stands before the
texts one. A .txt's Russian caption is an instruction too, about that very
file (bot/books.py passes its text's id).

- An action on a text ("положи в папку YKI", "назови …", "это
  продолжение") acts on the text of the caption, else the newest one
  stored in the last 30 minutes, else asks which of the three newest
  (buttons). A folder that is not there is offered: "Создать?" yes/no.
- "Как сказать", "проверь мой финский", grammar and an unclear request are
  answered in the chat; ➕ saves into "Общая" through bot/texts.py's
  chatadd: buttons.

Buttons keep what they act on in bot/texts.py's PendingStore, not in FSM
data. The user's text is never logged: the whole path runs with the
reader's RedactBookText on, and the lines carry the kind and counts only.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime

import openai
from aiogram import F, Router
from aiogram.filters import StateFilter
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kielikaveri import instructions, texts_core
from kielikaveri.bot.add import AddStates
from kielikaveri.bot.texts import (
    BREAKER_TEXT,
    OPENAI_DOWN_TEXT,
    PENDING,
    STALE_TEXT,
    TOO_LONG_TEXT,
    _Breakdown,
    _label,
    _open_text_markup,
    _Plus,
    _plus_keyboard,
)
from kielikaveri.cards_save import Usage
from kielikaveri.config import Settings
from kielikaveri.instructions import APPEND, MOVE, RENAME, TEXT_ACTION
from kielikaveri.lang_detect import has_cyrillic
from kielikaveri.llm.breaker import CallBreaker, CircuitOpenError
from kielikaveri.llm.client import make_client
from kielikaveri.reader.lookup import LookupFailedError, _book_text_in_flight

logger = logging.getLogger(__name__)

router = Router(name="instructions")

NO_OPENAI_TEXT = "Ответить не могу - не настроен OpenAI."
NO_TEXTS_TEXT = "Пока нет ни одного текста. Пришли текст на финском - он появится в 📄 Тексты."
WHICH_TEXT = "К какому тексту?"
NO_FOLDER_QUESTION = "Папки «{name}» нет. Создать?"
MOVED_TEXT = "📁 «{title}» - в папке «{folder}»."
RENAMED_TEXT = "✏️ Назвала текст «{title}»."
APPENDED_TEXT = "🔗 Дописала к тексту «{title}»."
NOT_MOVED_TEXT = "Хорошо, не переношу."
GONE_TEXT = "Не нашла этот текст - может быть, его удалили."
BAD_FOLDER_NAME = f"Имя папки - до {texts_core.MAX_FOLDER_NAME} знаков."
BAD_TITLE = f"Название - до {texts_core.MAX_TITLE} знаков."
BOOK_APPEND_TEXT = "Это книга - продолжение дописывается только к тексту."
NO_PREVIOUS_TEXT = "До этого текста ничего нет - дописывать не к чему."


@dataclass(frozen=True)
class _Action:
    """A text action waiting for a button: which text (`text_id`), or the
    choice of `choices`."""

    action: str
    argument: str
    text_id: str | None = None
    choices: tuple[str, ...] = ()


# --- the message -----------------------------------------------------------------------


# Not while add.py waits for an answer (a deck's name, a reply to its
# question): that still goes to it, as in bot/texts.py.
@router.message(
    F.text & ~F.text.startswith("/") & F.text.func(has_cyrillic),
    StateFilter(None, AddStates.choosing_deck),
)
async def instruction_message(
    message: Message,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    breaker: CallBreaker,
) -> None:
    await handle_instruction(message, session_factory, settings, breaker, message.text.strip())


async def handle_instruction(
    message: Message,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    breaker: CallBreaker,
    text: str,
    target_id: str | None = None,
) -> None:
    """`text` - the Russian instruction; `target_id` - the text it is about
    (a .txt's caption), else the newest one."""
    if not settings.openai_api_key:
        await message.answer(NO_OPENAI_TEXT)
        return
    client = make_client(settings.openai_api_key, settings.openai_timeout_seconds)
    usage = Usage()
    flag = _book_text_in_flight.set(True)
    try:
        raw = await instructions.ask(client, breaker, settings.openai_text_model, text, usage)
        instruction = await asyncio.to_thread(instructions.parse, raw)
    except CircuitOpenError:
        logger.warning("event=instructions.failed error=breaker")
        await message.answer(BREAKER_TEXT)
        return
    except (openai.APIError, LookupFailedError) as exc:
        # The class only: an API error's message can quote the request.
        logger.warning("event=instructions.failed error=%s", type(exc).__name__)
        await message.answer(OPENAI_DOWN_TEXT)
        return
    finally:
        _book_text_in_flight.reset(flag)
    logger.info(
        "event=instructions.message kind=%s action=%s caption=%s",
        instruction.kind,
        instruction.action,
        target_id is not None,
    )
    if instruction.kind == TEXT_ACTION:
        await _text_action(message, session_factory, settings, instruction, target_id)
        return
    reply, pluses = instructions.render(instruction)
    markup = None
    if pluses:
        breakdown = _Breakdown(
            "", reply, [_Plus(_label(p.label), p.candidate, context=p.context) for p in pluses]
        )
        markup = _plus_keyboard(PENDING.put(message.from_user.id, breakdown), breakdown.pluses)
    await message.answer(reply, reply_markup=markup)


# --- an action on a text ---------------------------------------------------------------


async def _text_action(
    message: Message,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    instruction: instructions.Instruction,
    target_id: str | None,
) -> None:
    user_id = message.from_user.id
    action = _Action(instruction.action, instruction.argument, target_id)
    if target_id is None:
        latest = await texts_core.latest_text(session_factory, user_id, datetime.now(UTC))
        if latest is None:
            await _ask_which(message, session_factory, action)
            return
        action = _Action(action.action, action.argument, latest["id"])
    await _apply(message, session_factory, settings, user_id, action)


async def _ask_which(
    message: Message, session_factory: async_sessionmaker[AsyncSession], action: _Action
) -> None:
    user_id = message.from_user.id
    recent = await texts_core.recent_texts(session_factory, user_id)
    if not recent:
        await message.answer(NO_TEXTS_TEXT)
        return
    pending = _Action(action.action, action.argument, choices=tuple(t["id"] for t in recent))
    key = PENDING.put(user_id, pending)
    await message.answer(
        WHICH_TEXT,
        reply_markup=InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text=f"📄 {_label(t['title'])}", callback_data=f"instr:pick:{key}:{i}"
                    )
                ]
                for i, t in enumerate(recent)
            ]
        ),
    )


async def _apply(
    message: Message,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    user_id: int,
    action: _Action,
    *,
    create: bool = False,
) -> None:
    """The action on `action.text_id`, answered in the chat. Every
    operation looks the text and the folder up by `user_id`."""
    text_id = action.text_id
    try:
        if action.action == MOVE:
            body = await texts_core.move_to_folder_named(
                session_factory, user_id, text_id, action.argument, create=create
            )
            reply = MOVED_TEXT.format(title=body["text"]["title"], folder=body["folder"]["name"])
        elif action.action == RENAME:
            body = await texts_core.update_text(
                session_factory, user_id, text_id, title=action.argument
            )
            reply = RENAMED_TEXT.format(title=body["text"]["title"])
        else:
            assert action.action == APPEND
            body = await texts_core.append_to_previous(session_factory, user_id, text_id)
            reply = APPENDED_TEXT.format(title=body["text"]["title"])
    except texts_core.NoFolderError as missing:
        key = PENDING.put(user_id, action)
        await message.answer(
            NO_FOLDER_QUESTION.format(name=missing.args[0]),
            reply_markup=InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(text="✅ Создать", callback_data=f"instr:mk:{key}"),
                        InlineKeyboardButton(text="❌ Нет", callback_data=f"instr:no:{key}"),
                    ]
                ]
            ),
        )
        return
    except texts_core.NotFoundError:
        reply, body = GONE_TEXT, None
    except texts_core.BadInputError as error:
        if error.reason == "too_long":
            limit = f"{texts_core.MAX_TEXT_CHARS:,}".replace(",", " ")
            reply = TOO_LONG_TEXT.format(limit=limit)
        else:
            reply = BAD_FOLDER_NAME if action.action == MOVE else BAD_TITLE
        body = None
    except texts_core.ConflictError as error:
        reply = BOOK_APPEND_TEXT if error.reason == "not_text" else NO_PREVIOUS_TEXT
        body = None
    logger.info("event=instructions.text_action action=%s done=%s", action.action, body is not None)
    markup = _open_text_markup(settings, body["text"]["id"]) if body is not None else None
    await message.answer(reply, reply_markup=markup)


def _pending(callback: CallbackQuery, key: str) -> _Action | None:
    # Taken out before anything yields: a double tap finds nothing.
    pending = PENDING.pop(callback.from_user.id, key)
    return pending if isinstance(pending, _Action) else None


@router.callback_query(F.data.startswith("instr:pick:"))
async def text_picked(
    callback: CallbackQuery,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
) -> None:
    key, _, raw_index = callback.data.removeprefix("instr:pick:").partition(":")
    pending = _pending(callback, key)
    index = int(raw_index) if raw_index.isdigit() else -1
    if pending is None or not 0 <= index < len(pending.choices):
        await callback.answer(STALE_TEXT, show_alert=True)
        return
    await callback.answer()
    action = _Action(pending.action, pending.argument, pending.choices[index])
    await _apply(callback.message, session_factory, settings, callback.from_user.id, action)


@router.callback_query(F.data.startswith("instr:mk:"))
async def folder_confirmed(
    callback: CallbackQuery,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
) -> None:
    pending = _pending(callback, callback.data.removeprefix("instr:mk:"))
    if pending is None:
        await callback.answer(STALE_TEXT, show_alert=True)
        return
    await callback.answer()
    await _apply(
        callback.message, session_factory, settings, callback.from_user.id, pending, create=True
    )


@router.callback_query(F.data.startswith("instr:no:"))
async def folder_declined(callback: CallbackQuery) -> None:
    _pending(callback, callback.data.removeprefix("instr:no:"))
    await callback.answer()
    await callback.message.answer(NOT_MOVED_TEXT)
