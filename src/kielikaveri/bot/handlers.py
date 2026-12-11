from __future__ import annotations

import logging
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
    WebAppInfo,
)

from kielikaveri.config import Settings

logger = logging.getLogger(__name__)

router = Router(name="core")

# Persistent menu (plan 2026-11-20-kirjakaveri-reader, П8/8.1, П11): the app
# only - "💬 Добавить" went in П11 (Т2): any text sent to the bot is taken as
# it is (bot/texts.py). Sent with /start and /help; is_persistent keeps it
# shown - without it Telegram lets the user fold it away and never brings it
# back. The button's label is the message text app_entry matches on.
APP_BUTTON_TEXT = "📱 Приложение"
MAIN_KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text=APP_BUTTON_TEXT)]],
    resize_keyboard=True,
    is_persistent=True,
)

SEND_TEXT_HINT = (
    "Просто пришли текст на финском - сохраню его в 📄 Тексты, во «📥 Входящие»: "
    "там по словам можно тапать и добавлять их в колоду. "
    "Слово или короткую фразу (до 5 слов) разберу прямо здесь, с ➕ в колоду «Общая». "
    "По-русски - вопрос или просьба, например «проверь мой финский: …»."
)


# The first thing a new user sees (plan 2026-11-20-kirjakaveri-reader, Р1):
# what to send and where the app is, short - the whole list is /help.
START_TEXT = (
    "Привет! Я Kielikaveri - помогаю учить финский по настоящим текстам.\n\n"
    "Что прислать:\n"
    "• текст на финском - сохраню во «📥 Входящие»; в приложении тапай по словам "
    "и добавляй их ➕ в колоду;\n"
    "• слово или фразу на финском (до 5 слов) - разберу прямо здесь;\n"
    "• фото страницы или файл книги (.txt, .epub, .fb2) - распознаю и сохраню текстом "
    "(книгу на русском или английском переведу на финский);\n"
    "• по-русски - вопрос или просьба: «как сказать по-фински …», "
    "«проверь мой финский: …».\n\n"
    "📱 Приложение (кнопка внизу) - тексты, учёба и колоды. Подробнее - /help."
)


@router.message(Command("start"))
async def start(message: Message) -> None:
    await message.answer(START_TEXT, reply_markup=MAIN_KEYBOARD)


HELP_TEXT = (
    "Что можно прислать:\n"
    "• текст на финском (больше 5 слов) - сохраню его в 📄 Тексты, во «📥 Входящие»: "
    "читай в приложении, тапай по словам, ➕ добавляет слово в колоду папки;\n"
    "• слово или фразу на финском (до 5 слов) - разберу здесь: лемма, форма, перевод "
    "и ➕ в колоду «Общая»;\n"
    "• текст на английском - спрошу, перевести ли его на финский как текст;\n"
    "• файл книги .txt, .epub, .fb2 или .fb2.zip: на финском - станет текстом, "
    "на русском или английском - книгой (переведу на финский по главам, она будет "
    "в папке «📚 Книги»); PDF и MOBI пока не читаю;\n"
    "• фото страницы с финским текстом, несколько фото одним альбомом или картинку "
    "файлом - распознаю и сохраню текстом во «📥 Входящие»; распознанное можно "
    "проверить и поправить в приложении.\n\n"
    "По-русски - просьба или вопрос:\n"
    "• «как сказать по-фински …» - варианты с разбором и ➕;\n"
    "• «проверь мой финский: …» - исправлю и объясню ошибки;\n"
    "• вопрос по грамматике - отвечу с примерами;\n"
    "• про последний текст: «положи в папку YKI», «назови Письмо из Kela», "
    "«это продолжение» (допишу к предыдущему тексту). То же можно написать подписью "
    "к файлу книги или к фото.\n\n"
    "/app - 📱 приложение: тексты и книги, учёба, колоды (поиск, правка и удаление слов)\n"
    "/help - эта справка"
)


@router.message(Command("help"))
async def help_(message: Message) -> None:
    await message.answer(HELP_TEXT, reply_markup=MAIN_KEYBOARD)


READER_NOT_CONFIGURED_TEXT = "Читалка не настроена."
APP_ENTRY_TEXT = "Тексты и книги, учёба и колоды - в приложении:"
APP_BUTTON = "📱 Открыть приложение"
LEARN_ENTRY_TEXT = "Карточки теперь учатся в читалке:"
LEARN_MOVED_TEXT = "Учёба теперь в читалке: 📚 Учить"
DECKS_ENTRY_TEXT = "Колоды теперь в читалке:"
DELETE_ENTRY_TEXT = "Слова теперь удаляются в читалке: найди слово поиском и нажми 🗑."
DECKS_MOVED_TEXT = "Колоды теперь в читалке: 🗂 Колоды"
OLD_PICKER_TEXT = "Эта подборка уже неактуальна - пришли текст ещё раз."
UNKNOWN_COMMAND_TEXT = "Не знаю такой команды. Список команд - /help"


def _web_app_markup(text: str, url: str) -> InlineKeyboardMarkup:
    # An inline button, not a reply-keyboard one: a Mini App opened from a
    # keyboard button gets no signed initData (sendData only), and
    # reader/auth.py needs it. Inline and menu buttons both pass it.
    return InlineKeyboardMarkup(
        inline_keyboard=[[InlineKeyboardButton(text=text, web_app=WebAppInfo(url=url))]]
    )


def with_query_param(url: str, name: str, value: str) -> str:
    """`url` with `name=value` in its query - added to whatever query it
    already has (replacing an old `name`), the fragment kept."""
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != name]
    query.append((name, value))
    return urlunsplit(parts._replace(query=urlencode(query)))


# The Mini App's entry (plan 2026-11-20-kirjakaveri-reader, П8/8.1): books,
# learning and decks. No MAIN_KEYBOARD here: a message has one markup, and this one is the inline
# web_app button (a reply-keyboard web_app button would get no initData).
@router.message(Command("app"))
@router.message(F.text == APP_BUTTON_TEXT)
async def app_entry(message: Message, settings: Settings) -> None:
    if not settings.reader_url:
        await message.answer(READER_NOT_CONFIGURED_TEXT)
        return
    await message.answer(
        APP_ENTRY_TEXT, reply_markup=_web_app_markup(APP_BUTTON, settings.reader_url)
    )


# Out of the commands menu since П8 (/app took its place), a typed /read
# still opens the reader on its default screen.
@router.message(Command("read"))
async def read(message: Message, settings: Settings) -> None:
    if not settings.reader_url:
        await message.answer(READER_NOT_CONFIGURED_TEXT)
        return
    await message.answer(
        "Открываю читалку:", reply_markup=_web_app_markup("📖 Открыть читалку", settings.reader_url)
    )


# Learning lives in the Mini App (plan 2026-11-20-kirjakaveri-reader, П5):
# a typed /learn only hands out the button that opens it.
# The bot's own review sessions are gone (У4).
@router.message(Command("learn"))
async def learn_entry(message: Message, settings: Settings) -> None:
    if not settings.reader_url:
        await message.answer(READER_NOT_CONFIGURED_TEXT)
        return
    url = with_query_param(settings.reader_url, "screen", "learn")
    await message.answer(LEARN_ENTRY_TEXT, reply_markup=_web_app_markup("📚 Учить", url))


# Buttons of old bot sessions still sit in the chat history - answered, so
# they don't spin, with no new message.
@router.callback_query(F.data.startswith("learn:"))
async def old_learn_button(callback: CallbackQuery) -> None:
    await callback.answer(LEARN_MOVED_TEXT)


# Decks live in the Mini App too (plan 2026-11-20-kirjakaveri-reader, П6/К3):
# a typed /decks only hands out the button that opens them.
@router.message(Command("decks"))
async def decks_entry(message: Message, settings: Settings) -> None:
    if not settings.reader_url:
        await message.answer(READER_NOT_CONFIGURED_TEXT)
        return
    url = with_query_param(settings.reader_url, "screen", "decks")
    await message.answer(DECKS_ENTRY_TEXT, reply_markup=_web_app_markup("🗂 Колоды", url))


# Out of the commands menu, but a typed /delete (with a word or without)
# still gets an answer: the reader's search, where 🗑 is - with the word
# already in the search field (plan П8, 8.5.3). The bot's own /delete is
# gone (П6/К4).
@router.message(Command("delete"))
async def delete_entry(message: Message, command: CommandObject, settings: Settings) -> None:
    if not settings.reader_url:
        await message.answer(READER_NOT_CONFIGURED_TEXT)
        return
    url = with_query_param(settings.reader_url, "screen", "search")
    word = (command.args or "").strip()
    if word:
        url = with_query_param(url, "q", word)
    await message.answer(DELETE_ENTRY_TEXT, reply_markup=_web_app_markup("🔎 Найти слово", url))


# The old deck screens' buttons (bot/decks.py, bot/edit.py and /delete's
# list, all gone since П6/К4) in the chat history - answered like
# old_learn_button.
@router.callback_query(F.data.startswith("decks:"))
@router.callback_query(F.data.startswith("noteedit"))
@router.callback_query(F.data.startswith("delnote:"))
async def old_decks_button(callback: CallbackQuery) -> None:
    await callback.answer(DECKS_MOVED_TEXT)


# The deck picker of the conversational /add (gone in П11, Т5) in the chat
# history: its words are not kept anywhere any more.
@router.callback_query(F.data.startswith("adddeck:"))
@router.callback_query(F.data.startswith("addnewdeck:"))
async def old_add_picker_button(callback: CallbackQuery) -> None:
    await callback.answer(OLD_PICKER_TEXT, show_alert=True)


# The last message handler of the core router, and no later router takes a
# "/...": every known command is matched above, so this is a typo or a
# removed command (/add since П11, Т5).
@router.message(F.text.startswith("/"))
async def unknown_command(message: Message) -> None:
    logger.debug("event=route.unknown_command")
    await message.answer(UNKNOWN_COMMAND_TEXT)
