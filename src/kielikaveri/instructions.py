"""Russian instructions to the bot (plan 2026-11-20-kirjakaveri-reader, "П11",
Т4) - the part without aiogram.

A Russian message is an instruction, never a text to translate. One model
call (strict schema, the bot's breaker) tells which and answers it at once:
- text_action: move the last text to a folder, rename it, or append it to
  the text before ("это продолжение"). The model only names the action and
  its argument; the target text and the folder are found by the code
  (texts_core), always by the user's id;
- how_to_say: one to three Finnish variants, each with its key words and a
  translation back into Russian;
- check: the user's Finnish corrected, the errors explained, the words
  worth learning;
- grammar: a short answer with examples;
- unclear: one question back. No waiting state: the next Russian message is
  a new instruction.

Lemmas shown are the FST's (reader.phrase's rule: the model's lemma only
when the FST has it for the word, else every FST lemma, else the word as
written with ⚠️). A ➕ saves through cards_save.save_candidate - the FST's
lemma and forms - into the deck "Общая".

Logs carry the kind, counts and tokens only - never the user's message or
the answer.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from kielikaveri.cards_save import DedupState, SaveOutcome, Usage, save_candidate
from kielikaveri.db.decks import get_or_create_common_deck
from kielikaveri.db.models import NoteKind
from kielikaveri.import_cards import SCHEMA_PATH
from kielikaveri.ingest import SURFACE_FIELD, existing_note_keys
from kielikaveri.llm.breaker import CallBreaker
from kielikaveri.logging_context import user_id_var
from kielikaveri.reader.lookup import KeyedLocks, LookupFailedError
from kielikaveri.reader.phrase import _word_lemma
from kielikaveri.translate.fst_check import words

logger = logging.getLogger(__name__)

TEXT_ACTION = "text_action"
HOW_TO_SAY = "how_to_say"
GRAMMAR = "grammar"
CHECK = "check"
UNCLEAR = "unclear"
KINDS = (TEXT_ACTION, HOW_TO_SAY, GRAMMAR, CHECK, UNCLEAR)

MOVE = "move_to_folder"
RENAME = "rename"
APPEND = "append_to_previous"
ACTIONS = (MOVE, RENAME, APPEND)

MAX_VARIANTS = 3
MAX_WORDS = 5
# Telegram's message cap is 4096: a field of the answer, and the message.
MAX_REPLY_CHARS = 3000
MAX_MESSAGE_CHARS = 4000
LABEL_CHARS = 32

UNCLEAR_TEXT = (
    "Не поняла, что сделать. Можно так: «как сказать по-фински …», «проверь мой финский: …», "
    "вопрос по грамматике или про последний текст: «положи в папку …», «назови …», "
    "«это продолжение»."
)

INTENT_SCHEMA_NAME = "bot_instruction"

_POS = json.loads(SCHEMA_PATH.read_text())["$defs"]["pos"]["enum"]
_WORD = {
    "type": "object",
    "additionalProperties": False,
    "required": ["surface", "lemma", "pos", "form_ru", "translation_ru"],
    "properties": {
        "surface": {"type": "string"},
        "lemma": {"type": "string"},
        "pos": {"type": "string", "enum": _POS},
        "form_ru": {"type": "string"},
        "translation_ru": {"type": "string"},
    },
}
INTENT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "kind",
        "action",
        "folder",
        "title",
        "reply_ru",
        "variants",
        "corrected_fi",
        "errors",
        "to_learn",
    ],
    "properties": {
        "kind": {"type": "string", "enum": list(KINDS)},
        "action": {"type": ["string", "null"], "enum": [*ACTIONS, None]},
        "folder": {"type": ["string", "null"]},
        "title": {"type": ["string", "null"]},
        "reply_ru": {"type": "string"},
        "variants": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["fi", "back_ru", "words"],
                "properties": {
                    "fi": {"type": "string"},
                    "back_ru": {"type": "string"},
                    "words": {"type": "array", "items": _WORD},
                },
            },
        },
        "corrected_fi": {"type": ["string", "null"]},
        "errors": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["wrong", "right", "explanation_ru"],
                "properties": {
                    "wrong": {"type": "string"},
                    "right": {"type": "string"},
                    "explanation_ru": {"type": "string"},
                },
            },
        },
        "to_learn": {"type": "array", "items": _WORD},
    },
}

INTENT_INSTRUCTIONS = """\
Ты - помощник в Telegram-боте для изучения финского. Ученица пишет тебе по-русски. \
Это всегда инструкция или вопрос, а не текст для перевода. Определи вид (`kind`) и \
сразу ответь.

1. `text_action` - просьба что-то сделать с её последним текстом в боте:
   - «положи в папку YKI», «в папку работа» -> `action: "move_to_folder"`, \
`folder` - имя папки ровно как она его написала, без кавычек и без слова «папка»;
   - «назови Письмо из Kela», «переименуй в …» -> `action: "rename"`, `title` - \
новое название ровно как она его написала, без кавычек;
   - «это продолжение», «продолжение прошлого», «склей с предыдущим» -> \
`action: "append_to_previous"`.
   `reply_ru` - пустая строка: действие выполнит бот, ты его не выполняешь и не \
говоришь, что выполнила.
2. `how_to_say` - «как сказать по-фински …», «как будет …», «переведи на финский …». \
`variants` - от одного до трёх естественных вариантов (`fi`), от самого обычного; \
`back_ru` - точный перевод варианта обратно на русский; `words` - до пяти главных \
слов варианта (без служебных): `surface` - слово ровно как в `fi`, `lemma` - его \
словарная форма, `pos`, `form_ru` - форма по-русски коротко («партитив ед. ч.»), \
`translation_ru` - перевод слова. `reply_ru` - одна короткая фраза о разнице \
вариантов или пустая строка.
3. `check` - «проверь мой финский: …», свой перевод на проверку. `corrected_fi` - \
исправленный текст целиком (если ошибок нет - тот же текст); `errors` - каждая \
ошибка: `wrong` - как было, `right` - как надо, `explanation_ru` - коротко почему; \
`to_learn` - до пяти слов из `corrected_fi`, которые стоит выучить (те, в которых \
она ошиблась, или новые), поля как у `words`; `reply_ru` - одна фраза общего \
впечатления.
4. `grammar` - вопрос по грамматике или о языке. `reply_ru` - короткий ответ \
(до 10 строк) с 1-3 примерами на финском и их переводом.
5. `unclear` - непонятно, что нужно. `reply_ru` - один короткий уточняющий вопрос.

Поля, которые к виду не относятся: строки - null, списки - пустые, `reply_ru` - \
пустая строка, если не сказано иное. Финские слова и предложения - только финские, \
не подставляй русский или английский. Ответ - простой текст без Markdown.
"""


# --- the answer ------------------------------------------------------------------------


@dataclass(frozen=True)
class Word:
    surface: str
    lemma: str  # the FST's (see shown_lemma)
    model_lemma: str
    pos: str
    form_ru: str
    translation_ru: str
    unknown: bool  # the FST has no reading of the word: ⚠️


@dataclass(frozen=True)
class Variant:
    fi: str
    back_ru: str
    words: list[Word]


@dataclass(frozen=True)
class Error:
    wrong: str
    right: str
    explanation_ru: str


@dataclass(frozen=True)
class Instruction:
    kind: str
    reply: str = ""
    action: str | None = None
    # The action's argument: a folder's name (move) or a title (rename).
    argument: str = ""
    variants: list[Variant] = field(default_factory=list)
    corrected: str = ""
    errors: list[Error] = field(default_factory=list)
    to_learn: list[Word] = field(default_factory=list)


@dataclass(frozen=True)
class Plus:
    """One ➕ of an answer: a ready card candidate and its context (the
    sentence it comes from)."""

    label: str
    candidate: dict
    context: str


def _clean(value: object) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _text(value: object) -> str:
    """A multi-line answer: lines kept, spaces inside them squeezed."""
    if not isinstance(value, str):
        return ""
    lines = [" ".join(line.split()) for line in value.strip().splitlines()]
    return "\n".join(lines)[:MAX_REPLY_CHARS].strip()


def shown_lemma(surface: str, model_lemma: str) -> tuple[str, bool]:
    """(the lemma to show, unknown): the model's only when the FST has it
    for the word; never a form only the model made up. Calls the FST."""
    found = words(surface)
    if len(found) != 1:
        # Not one word ("pitää huolta"): the model's lemma, checked by the
        # FST word by word when it is saved.
        return model_lemma or surface, False
    return _word_lemma(found[0], model_lemma or None)


def _words(items: object) -> list[Word]:
    result: list[Word] = []
    for item in items if isinstance(items, list) else []:
        surface = _clean(item.get("surface"))
        if not surface:
            continue
        model_lemma = _clean(item.get("lemma"))
        lemma, unknown = shown_lemma(surface, model_lemma)
        result.append(
            Word(
                surface=surface,
                lemma=lemma,
                model_lemma=model_lemma,
                pos=item.get("pos"),
                form_ru=_clean(item.get("form_ru")),
                translation_ru=_clean(item.get("translation_ru")),
                unknown=unknown,
            )
        )
        if len(result) == MAX_WORDS:
            break
    return result


def parse(answer: dict) -> Instruction:
    """The model's answer, checked and cleaned, its lemmas the FST's. An
    answer that does not hold together (an action without its argument,
    variants without Finnish) is `unclear`. Calls the FST: run it off the
    event loop."""
    kind = answer.get("kind")
    reply = _text(answer.get("reply_ru"))
    if kind == TEXT_ACTION:
        action = answer.get("action")
        argument = ""
        if action == MOVE:
            argument = _clean(answer.get("folder")).strip("«»\"'")
        elif action == RENAME:
            argument = _clean(answer.get("title")).strip("«»\"'")
        if action in ACTIONS and (argument or action == APPEND):
            return Instruction(TEXT_ACTION, action=action, argument=argument)
    elif kind == HOW_TO_SAY:
        variants = []
        for item in answer.get("variants") or []:
            fi = _clean(item.get("fi"))
            if fi:
                variants.append(Variant(fi, _clean(item.get("back_ru")), _words(item.get("words"))))
        if variants:
            return Instruction(HOW_TO_SAY, reply=reply, variants=variants[:MAX_VARIANTS])
    elif kind == CHECK:
        corrected = _text(answer.get("corrected_fi"))
        if corrected:
            errors = [
                Error(
                    _clean(e.get("wrong")), _clean(e.get("right")), _clean(e.get("explanation_ru"))
                )
                for e in answer.get("errors") or []
                if _clean(e.get("right")) or _clean(e.get("wrong"))
            ]
            return Instruction(
                CHECK,
                reply=reply,
                corrected=corrected,
                errors=errors,
                to_learn=_words(answer.get("to_learn")),
            )
    elif kind in (GRAMMAR, UNCLEAR) and reply:
        return Instruction(kind, reply=reply)
    return Instruction(UNCLEAR, reply=UNCLEAR_TEXT)


async def ask(
    client: AsyncOpenAI, breaker: CallBreaker, model: str, message: str, usage: Usage
) -> dict:
    """The model's raw answer to the instruction. Raises CircuitOpenError
    (the breaker), openai.APIError, LookupFailedError (nothing usable)."""
    breaker.check(datetime.now(UTC))
    started = time.monotonic()
    response = await client.responses.create(
        model=model,
        instructions=INTENT_INSTRUCTIONS,
        input=message,
        text={
            "format": {
                "type": "json_schema",
                "name": INTENT_SCHEMA_NAME,
                "schema": INTENT_SCHEMA,
                "strict": True,
            }
        },
    )
    usage.input += response.usage.input_tokens
    usage.output += response.usage.output_tokens
    try:
        answer = json.loads((response.output_text or "").strip())
    except json.JSONDecodeError:
        raise LookupFailedError("response is not JSON") from None
    if not isinstance(answer, dict) or set(answer) != set(INTENT_SCHEMA["required"]):
        raise LookupFailedError("response does not match the schema")
    logger.info(
        "event=instructions.answer user_id=%s kind=%s input_tokens=%d output_tokens=%d "
        "duration_ms=%d",
        user_id_var.get(),
        answer.get("kind"),
        response.usage.input_tokens,
        response.usage.output_tokens,
        (time.monotonic() - started) * 1000,
    )
    return answer


# --- the reply -------------------------------------------------------------------------

NOT_IN_DICTIONARY_HINT = "⚠️ - не нашла в словаре, проверь написание."


def label(value: str) -> str:
    value = " ".join(value.split())
    return value if len(value) <= LABEL_CHARS else value[: LABEL_CHARS - 1] + "…"


def _word_line(word: Word) -> str:
    head = (
        word.lemma
        if word.surface.lower() == word.lemma.lower()
        else f"{word.surface} - {word.lemma}"
    )
    parts = [part for part in (word.form_ru, word.translation_ru) if part]
    return f"• {head}" + (" ⚠️" if word.unknown else "") + (f": {', '.join(parts)}" if parts else "")


def _word_candidate(word: Word, example_fi: str, example_ru: str) -> dict:
    # The FST's lemma when it settled on one; "kuvi / kuva" - the model's,
    # and the save picks among the FST's by the surface (resolve_note_lemma).
    lemma = word.model_lemma if " / " in word.lemma or not word.lemma else word.lemma
    return {
        "kind": NoteKind.word.value,
        "lemma": lemma,
        "pos": word.pos,
        "translation_ru": word.translation_ru,
        "example_fi": example_fi,
        "example_ru": example_ru or word.translation_ru,
        SURFACE_FIELD: word.surface,
    }


def _pattern_candidate(variant: Variant) -> dict:
    return {
        "kind": NoteKind.pattern.value,
        "lemma": variant.fi.rstrip(".!?…"),
        "translation_ru": variant.back_ru,
        "example_fi": variant.fi,
        "example_ru": variant.back_ru,
        "meta": {
            "words": [
                {
                    "surface": w.surface,
                    "lemma": w.lemma,
                    "form_ru": w.form_ru,
                    "translation_ru": w.translation_ru,
                }
                for w in variant.words
            ]
        },
    }


def _add_plus(pluses: list[Plus], plus: Plus) -> None:
    if all(p.label != plus.label for p in pluses):
        pluses.append(plus)


def render(instruction: Instruction) -> tuple[str, list[Plus]]:
    """The chat answer to how_to_say, check, grammar and unclear, and its ➕,
    cut to one Telegram message. text_action is the bot's: it answers with
    what was done."""
    text, pluses = _render(instruction)
    if len(text) > MAX_MESSAGE_CHARS:
        text = text[: MAX_MESSAGE_CHARS - 1] + "…"
    return text, pluses


def _render(instruction: Instruction) -> tuple[str, list[Plus]]:
    if instruction.kind == HOW_TO_SAY:
        lines: list[str] = []
        pluses: list[Plus] = []
        unknown = False
        for variant in instruction.variants:
            if lines:
                lines.append("")
            lines.append(f"🇫🇮 {variant.fi}")
            if variant.back_ru:
                lines.append(f"Обратно: {variant.back_ru}")
            lines.extend(_word_line(w) for w in variant.words)
            unknown = unknown or any(w.unknown for w in variant.words)
            if len(words(variant.fi)) > 1:
                _add_plus(pluses, Plus(label(variant.fi), _pattern_candidate(variant), variant.fi))
            for w in variant.words:
                candidate = _word_candidate(w, variant.fi, variant.back_ru)
                _add_plus(pluses, Plus(label(candidate["lemma"]), candidate, variant.fi))
        if instruction.reply:
            lines += ["", instruction.reply]
        if unknown:
            lines.append(NOT_IN_DICTIONARY_HINT)
        return "\n".join(lines), pluses
    if instruction.kind == CHECK:
        lines = [f"✅ {instruction.corrected}"]
        if instruction.errors:
            lines.append("")
            for error in instruction.errors:
                change = f"{error.wrong} → {error.right}" if error.wrong else error.right
                lines.append(
                    f"• {change}" + (f": {error.explanation_ru}" if error.explanation_ru else "")
                )
        else:
            lines.append("Ошибок не нашла.")
        if instruction.reply:
            lines += ["", instruction.reply]
        pluses = []
        if instruction.to_learn:
            lines += ["", "Стоит выучить:"]
            lines.extend(_word_line(w) for w in instruction.to_learn)
            if any(w.unknown for w in instruction.to_learn):
                lines.append(NOT_IN_DICTIONARY_HINT)
            for w in instruction.to_learn:
                candidate = _word_candidate(w, instruction.corrected, "")
                _add_plus(pluses, Plus(label(candidate["lemma"]), candidate, instruction.corrected))
        return "\n".join(lines), pluses
    return instruction.reply, []


# --- ➕ ---------------------------------------------------------------------------------

# ➕ into "Общая": one at a time per user, so two taps make one deck.
_COMMON_DECK_LOCKS = KeyedLocks()


async def save_in_common(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    user_id: int,
    candidate: dict,
    context: str,
    origin: str = "text",
) -> tuple[SaveOutcome, str]:
    """A candidate saved into the user's "Общая" (made if needed) through
    cards_save - the FST's lemma and forms: (the outcome, the deck's name).
    Shared with the chat's Finnish breakdown (bot/texts.py)."""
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
