"""Texts in the bot (plan 2026-11-20-kirjakaveri-reader, "П11", Т2):
bot/texts.py and the .txt path of bot/books.py, through bot/main.py's real
Dispatcher. The FST is real; OpenAI is reader_helpers' fake answering by
schema name, /add's chat turn a mock."""

import io
import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest
from aiogram import Bot
from aiogram.fsm.storage.base import StorageKey
from aiogram.methods import SendMessage
from aiogram.types import Chat, Document, InlineKeyboardMarkup, Update
from aiogram.types import Message as TgMessage
from bot_helpers import (
    RecordingSession,
    make_breaker,
    make_settings,
    routed_dispatcher,
    tg_callback_update,
    tg_text_update,
    tg_user,
)
from conftest import add_users, copy_db
from reader_helpers import FakeOpenAI
from sqlalchemy import select, update
from test_instructions import AT_HOME, answer

from kielikaveri.bot import instructions as bot_instructions
from kielikaveri.bot import texts as bot_texts
from kielikaveri.bot.add import AddStates
from kielikaveri.bot.handlers import MAIN_KEYBOARD, SEND_TEXT_HINT
from kielikaveri.bot.texts import (
    NO_OPENAI_TEXT,
    NOT_IN_DICTIONARY_HINT,
    SHORT_ENGLISH_TEXT,
    TRANSLATE_QUESTION,
)
from kielikaveri.db.engine import make_engine, make_session_factory
from kielikaveri.db.folders import BOOKS_NAME, INBOX_NAME
from kielikaveri.db.models import Book, BookChapter, ChapterStatus, Deck, Folder, Note
from kielikaveri.ingest import TokenUsage
from kielikaveri.instructions import (
    APPEND,
    GRAMMAR,
    INTENT_SCHEMA_NAME,
    MOVE,
    RENAME,
    TEXT_ACTION,
)
from kielikaveri.reader.fi_lookup import FI_LOOKUP_SCHEMA_NAME
from kielikaveri.reader.fi_phrase import FI_PHRASE_SCHEMA_NAME
from kielikaveri.texts_core import TITLE_SCHEMA_NAME

READER_URL = "https://reader.example/app?v=3"

LONG_FI = (
    "Huomenna sataa lunta koko päivän, joten ota lämmin takki mukaan.\n"
    "Bussit kulkevat myöhässä, ja kannattaa lähteä aikaisin."
)
LONG_FI_TITLE = "Про снег и автобусы"
LONG_EN = "This is a test message with some words in it, please translate it for me."
RUSSIAN = "Привет, как сказать по-фински «я устала»?"

WORDS = {
    "kirjastosa": {
        "lemma": "kirjasto",
        "pos": "substantiivi",
        "form_ru": "инессив ед. ч. (с опечаткой)",
        "translation_ru": "библиотека",
        "puhekieli": None,
    },
    "talossa": {
        "lemma": "talo",
        "pos": "substantiivi",
        "form_ru": "инессив ед. ч., „в доме“",
        "translation_ru": "дом",
        "puhekieli": None,
    },
    "Asun": {
        "lemma": "asua",
        "pos": "verbi",
        "form_ru": "презенс, 1 л. ед. ч.",
        "translation_ru": "жить",
        "puhekieli": None,
    },
    "Helsingissä": {
        "lemma": "Helsinki",
        "pos": "substantiivi",
        "form_ru": "инессив ед. ч., „в Хельсинки“",
        "translation_ru": "Хельсинки",
        "puhekieli": None,
    },
}
PHRASE = {
    "is_idiom": False,
    "phrase_fi": "Asun Helsingissä",
    "translation_ru": "живу в Хельсинки",
    "words": [
        {
            "surface": "Asun",
            "lemma": "asua",
            "form_ru": "презенс, 1 л. ед. ч.",
            "translation_ru": "живу",
            "is_proper": False,
        },
        {
            "surface": "Helsingissä",
            "lemma": "Helsinki",
            "form_ru": "инессив ед. ч.",
            "translation_ru": "в Хельсинки",
            "is_proper": True,
        },
    ],
    "note_ru": "",
    "suggestion": None,
    "sentence_ru": "Я живу в Хельсинки.",
}


def _with_sentence(payload: dict, answer: dict) -> dict:
    """The answer with sentence_ru only when the request's schema asks for it."""
    answer = dict(answer)
    if "sentence_ru" in payload["_request"]["text"]["format"]["schema"]["properties"]:
        answer["sentence_ru"] = "Перевод предложения."
    else:
        answer.pop("sentence_ru", None)
    return answer


# The instruction's answer: a test sets it before sending Russian.
INSTRUCTION = {"answer": answer(kind=GRAMMAR, reply_ru="Ответ по грамматике.")}


def texts_openai() -> FakeOpenAI:
    """The fi lookup, the fi phrase, the title and the instruction; any
    other call (the lemma or forms settling) fails the test. PHRASE, WORDS
    and INSTRUCTION are read at call time: a test may patch them."""
    return FakeOpenAI(
        {
            INTENT_SCHEMA_NAME: lambda p: INSTRUCTION["answer"],
            TITLE_SCHEMA_NAME: lambda p: {"title": LONG_FI_TITLE},
            FI_LOOKUP_SCHEMA_NAME: lambda p: _with_sentence(p, WORDS[p["word"]]),
            FI_PHRASE_SCHEMA_NAME: lambda p: _with_sentence(p, PHRASE),
        }
    )


@pytest.fixture
async def session_factory(db_template, tmp_path):
    engine = make_engine(copy_db(db_template, tmp_path / "test.db"))
    factory = make_session_factory(engine)
    await add_users(factory, 1)
    yield factory
    await engine.dispose()


def tg_document_update(
    update_id: int, file_name: str, size: int, caption: str | None = None
) -> Update:
    return Update(
        update_id=update_id,
        message=TgMessage(
            message_id=update_id,
            date=datetime.now(UTC),
            chat=Chat(id=1, type="private"),
            from_user=tg_user(),
            document=Document(
                file_id="f",
                file_unique_id="u",
                file_name=file_name,
                mime_type="text/plain",
                file_size=size,
            ),
            caption=caption,
        ),
    )


@pytest.fixture
async def routed(session_factory, monkeypatch):
    fake = texts_openai()
    monkeypatch.setattr(bot_texts, "make_client", lambda *a, **k: fake)
    monkeypatch.setattr(bot_instructions, "make_client", lambda *a, **k: fake)
    check = AsyncMock(return_value=("Ответ по-русски", False, [], TokenUsage(1, 1, 2)))
    monkeypatch.setattr("kielikaveri.bot.add.check_and_suggest", check)
    content = {"bytes": b""}
    monkeypatch.setattr(
        Bot, "download", AsyncMock(side_effect=lambda *a, **k: io.BytesIO(content["bytes"]))
    )
    dp = routed_dispatcher()
    telegram = RecordingSession()
    bot = Bot(token="42:TEST", session=telegram)
    key = StorageKey(bot_id=bot.id, chat_id=1, user_id=1)
    await dp.storage.set_state(key, None)
    await dp.storage.set_data(key, {})
    translator = MagicMock()
    settings = {"value": make_settings(reader_url=READER_URL)}

    async def feed(update) -> list[SendMessage]:
        since = len(telegram.sent)
        await dp.feed_update(
            bot,
            update,
            session_factory=session_factory,
            settings=settings["value"],
            breaker=make_breaker(),
            translator=translator,
        )
        return [m for m in telegram.sent[since:] if isinstance(m, SendMessage)]

    async def send(text: str) -> list[SendMessage]:
        return await feed(tg_text_update(len(telegram.sent) + 1, text))

    async def tap(data: str) -> list[SendMessage]:
        return await feed(tg_callback_update(len(telegram.sent) + 1, data))

    async def upload(
        text: str, encoding: str = "utf-8", name: str = "teksti.txt", caption: str | None = None
    ):
        content["bytes"] = text.encode(encoding)
        update = tg_document_update(len(telegram.sent) + 1, name, len(content["bytes"]), caption)
        return await feed(update)

    yield SimpleNamespace(
        send=send,
        tap=tap,
        upload=upload,
        fake=fake,
        check=check,
        translator=translator,
        settings=settings,
        telegram=telegram,
        set_state=lambda state, data=None: _set_state(dp, key, state, data),
    )
    await dp.storage.set_state(key, None)
    await dp.storage.set_data(key, {})


async def _set_state(dp, key, state, data):
    await dp.storage.set_state(key, state)
    await dp.storage.set_data(key, data or {})


async def _books(session_factory) -> list[Book]:
    async with session_factory() as session:
        return list((await session.scalars(select(Book))).all())


async def _folder_name(session_factory, folder_id: str) -> str:
    async with session_factory() as session:
        return (await session.get(Folder, folder_id)).name


def _buttons(message: SendMessage) -> list:
    markup = message.reply_markup
    assert isinstance(markup, InlineKeyboardMarkup)
    return [button for row in markup.inline_keyboard for button in row]


# --- a long Finnish message -> a text --------------------------------------------------


async def test_long_finnish_message_becomes_a_text_with_its_button(routed, session_factory):
    [reply] = await routed.send(LONG_FI)

    [book] = await _books(session_factory)
    assert (book.kind, book.source_lang, book.title) == ("text", "fi", LONG_FI_TITLE)
    assert await _folder_name(session_factory, book.folder_id) == INBOX_NAME
    assert reply.text == f"📄 Сохранила «{LONG_FI_TITLE}» во Входящие"
    [button] = _buttons(reply)
    url = urlsplit(button.web_app.url)
    assert parse_qs(url.query) == {"v": ["3"], "screen": ["text"], "id": [book.id]}
    async with session_factory() as session:
        [chapter] = (await session.scalars(select(BookChapter))).all()
    assert chapter.status is ChapterStatus.done
    assert chapter.fi_paragraphs == LONG_FI.split("\n")
    # Nothing translated, no lookup: only the title was asked for.
    assert len(routed.fake.calls(TITLE_SCHEMA_NAME)) == 1
    assert len(routed.fake.requests) == 1
    routed.check.assert_not_awaited()


async def test_the_same_text_again_answers_with_the_saved_one(routed, session_factory):
    await routed.send(LONG_FI)
    [reply] = await routed.send(LONG_FI)

    [book] = await _books(session_factory)
    assert reply.text == f"Этот текст уже сохранён: «{LONG_FI_TITLE}»"
    [button] = _buttons(reply)
    assert parse_qs(urlsplit(button.web_app.url).query)["id"] == [book.id]


async def test_without_openai_the_text_is_named_by_its_first_words(routed, session_factory):
    routed.settings["value"] = make_settings(openai_api_key="", reader_url=READER_URL)

    [reply] = await routed.send(LONG_FI)

    [book] = await _books(session_factory)
    assert book.title == "Huomenna sataa lunta koko päivän joten …"
    assert reply.text == f"📄 Сохранила «{book.title}» во Входящие"
    assert routed.fake.requests == []


async def test_without_reader_url_the_text_is_saved_without_a_button(routed, session_factory):
    routed.settings["value"] = make_settings(reader_url="")

    [reply] = await routed.send(LONG_FI)

    assert reply.text.startswith("📄 Сохранила")
    assert reply.reply_markup is None


# --- a short Finnish message -> a breakdown in the chat --------------------------------


async def _notes(session_factory) -> list[tuple[str, str | None, str, str]]:
    async with session_factory() as session:
        rows = await session.execute(
            select(Note.lemma, Note.pos, Note.kind, Deck.name).join(Deck, Note.deck_id == Deck.id)
        )
        return sorted(tuple(row) for row in rows)


async def test_one_finnish_word_is_explained_with_a_plus_into_common(routed, session_factory):
    async with session_factory() as session:
        # Not the first deck: ➕ goes to "Общая" all the same.
        session.add(Deck(user_id=1, name="YKI"))
        await session.commit()

    [reply] = await routed.send("talossa")

    assert reply.text.splitlines() == [
        "🇫🇮 talossa - talo",
        "Форма: инессив ед. ч., „в доме“",
        "Перевод: дом",
    ]
    [plus] = _buttons(reply)
    assert plus.text == "➕ talo"
    assert await _books(session_factory) == []
    routed.check.assert_not_awaited()

    [saved] = await routed.tap(plus.callback_data)
    [again] = await routed.tap(plus.callback_data)

    assert saved.text == "➕ «talo» - в колоде «Общая»."
    assert again.text == "«talo» уже есть в колоде «Общая»."
    assert await _notes(session_factory) == [("talo", "substantiivi", "word", "Общая")]
    # One lookup: the ➕ took the breakdown's answer.
    assert len(routed.fake.calls(FI_LOOKUP_SCHEMA_NAME)) == 1


async def test_a_short_phrase_is_explained_by_the_fst(routed, session_factory):
    [reply] = await routed.send("Asun Helsingissä")

    lines = reply.text.splitlines()
    # A free combination as the message spells it, the sentence's capital
    # dropped (phrase.finish): asun is no name.
    assert lines[0] == "🇫🇮 asun Helsingissä - живу в Хельсинки"
    assert "• Asun - asua: презенс, 1 л. ед. ч., живу" in lines
    assert "• Helsingissä - Helsinki: инессив ед. ч., в Хельсинки" in lines
    assert [b.text for b in _buttons(reply)] == [
        "➕ asun Helsingissä",
        "➕ asua",
        "➕ Helsinki",
    ]
    phrase_plus, word_plus, _ = _buttons(reply)

    [phrase_saved] = await routed.tap(phrase_plus.callback_data)
    [word_saved] = await routed.tap(word_plus.callback_data)

    assert phrase_saved.text == "➕ «asun Helsingissä» - в колоде «Общая»."
    assert word_saved.text == "➕ «asua» - в колоде «Общая»."
    assert await _notes(session_factory) == [
        ("asua", "verbi", "word", "Общая"),
        ("asun Helsingissä", None, "pattern", "Общая"),
    ]
    # The word's ➕ looked the word up in the message.
    assert len(routed.fake.calls(FI_PHRASE_SCHEMA_NAME)) == 1
    assert len(routed.fake.calls(FI_LOOKUP_SCHEMA_NAME)) == 1


async def test_a_made_up_lemma_never_reaches_the_breakdown(routed, monkeypatch):
    invented = {**PHRASE, "words": [{**w, "lemma": w["lemma"] + "xx"} for w in PHRASE["words"]]}
    monkeypatch.setitem(globals(), "PHRASE", invented)

    [reply] = await routed.send("Asun Helsingissä")

    # The model named none of the FST's lemmas: all of them are shown, and
    # the word's ➕ is labelled by the word - its lookup decides.
    assert "xx" not in reply.text
    assert "• Asun - asua / asu: презенс, 1 л. ед. ч., живу" in reply.text.splitlines()
    assert [b.text for b in _buttons(reply)][1] == "➕ Asun"


async def test_without_openai_a_short_message_says_so(routed, session_factory):
    routed.settings["value"] = make_settings(openai_api_key="", reader_url=READER_URL)

    [reply] = await routed.send("talossa")

    assert reply.text == NO_OPENAI_TEXT
    assert routed.fake.requests == []


async def test_a_stale_plus_answers_with_an_alert(routed):
    sent_before = len(routed.telegram.sent)
    replies = await routed.tap("chatadd:000000000000:0")

    assert replies == []
    [answer] = routed.telegram.sent[sent_before:]
    assert answer.show_alert is True


# --- English and Russian ---------------------------------------------------------------


async def test_english_asks_no_stores_nothing_and_yes_makes_a_book_in_books(
    routed, session_factory
):
    [question] = await routed.send(LONG_EN)
    assert question.text == TRANSLATE_QUESTION
    _yes, no = _buttons(question)
    [declined] = await routed.tap(no.callback_data)
    assert declined.text == "Хорошо, не перевожу."
    assert await _books(session_factory) == []

    [question] = await routed.send(LONG_EN)
    yes, _no = _buttons(question)
    [reply] = await routed.tap(yes.callback_data)
    again = await routed.tap(yes.callback_data)

    [book] = await _books(session_factory)
    assert (book.kind, book.source_lang) == ("book", "en")
    assert await _folder_name(session_factory, book.folder_id) == BOOKS_NAME
    assert reply.text.startswith("Перевожу как книгу: «")
    assert "глав - 1, папка «📚 Книги»" in reply.text
    async with session_factory() as session:
        [chapter] = (await session.scalars(select(BookChapter))).all()
    assert chapter.status is ChapterStatus.queued
    routed.translator.wake.assert_called_once()
    assert again == []  # the second tap: an alert, nothing stored twice
    routed.check.assert_not_awaited()


async def test_english_too_many_chapters_is_refused(routed, session_factory, monkeypatch):
    monkeypatch.setattr(bot_texts, "MAX_CHAPTERS", 0)
    [question] = await routed.send(LONG_EN)

    [reply] = await routed.tap(_buttons(question)[0].callback_data)

    assert "слишком много" in reply.text
    assert await _books(session_factory) == []
    routed.translator.wake.assert_not_called()


async def test_english_again_names_the_folder_it_lies_in_now(routed, session_factory):
    [question] = await routed.send(LONG_EN)
    await routed.tap(_buttons(question)[0].callback_data)
    [book] = await _books(session_factory)
    async with session_factory() as session:
        folder = Folder(user_id=1, name="YKI")
        session.add(folder)
        await session.flush()
        (await session.get(Book, book.id)).folder_id = folder.id
        await session.commit()

    [again] = await routed.send(LONG_EN)
    [reply] = await routed.tap(_buttons(again)[0].callback_data)

    assert reply.text == f"Этот текст уже есть: «{book.title}», папка «YKI»."
    routed.translator.wake.assert_called_once()


async def test_short_english_gets_a_hint_not_a_breakdown_nor_a_book(routed, session_factory):
    # Which short messages are English: test_lang_detect.
    [reply] = await routed.send("I am at home")

    assert reply.text == SHORT_ENGLISH_TEXT
    assert routed.fake.requests == []
    assert await _books(session_factory) == []


@pytest.mark.parametrize("text", ["kirjastosa", "Mä en tiiä"])
async def test_a_short_message_the_fst_lacks_is_explained_not_asked_about(
    routed, session_factory, text
):
    # A typo or puhekieli: no FST reading, still Finnish (test_lang_detect) -
    # a breakdown: of a word, or of a phrase with the "not in the dictionary" hint.
    [reply] = await routed.send(text)

    assert reply.text != TRANSLATE_QUESTION
    assert _buttons(reply)[0].text.startswith("➕")
    if " " in text:
        assert NOT_IN_DICTIONARY_HINT in reply.text
    assert await _books(session_factory) == []


async def test_a_phrase_words_plus_keeps_the_lemma_on_its_button(
    routed, session_factory, monkeypatch
):
    # The tap's lookup answers another lemma than the breakdown showed.
    monkeypatch.setitem(WORDS, "Asun", {**WORDS["Asun"], "lemma": "asu", "pos": "substantiivi"})
    [reply] = await routed.send("Asun Helsingissä")
    word_plus = _buttons(reply)[1]
    assert word_plus.text == "➕ asua"

    [saved] = await routed.tap(word_plus.callback_data)

    assert saved.text == "➕ «asua» - в колоде «Общая»."
    assert await _notes(session_factory) == [("asua", "verbi", "word", "Общая")]


@pytest.mark.parametrize(
    "text", [RUSSIAN, "проверь мой финский: Minä asun Helsingissä nyt jo kauan"]
)
async def test_russian_is_an_instruction_never_a_text_nor_add(routed, session_factory, text):
    [reply] = await routed.send(text)

    assert reply.text == "Ответ по грамматике."
    [call] = routed.fake.calls(INTENT_SCHEMA_NAME)
    assert call["input"] == text
    assert len(routed.fake.requests) == 1
    routed.check.assert_not_awaited()
    assert await _books(session_factory) == []


async def test_finnish_while_add_waits_for_an_answer_goes_to_add(routed, session_factory):
    await routed.set_state(AddStates.awaiting_instruction, {"pending_text": "Haen töitä."})

    await routed.send(LONG_FI)

    routed.check.assert_awaited_once()
    assert await _books(session_factory) == []


async def test_no_words_gets_the_hint(routed):
    [reply] = await routed.send("123 456")

    assert reply.text.endswith(SEND_TEXT_HINT)


# --- .txt ------------------------------------------------------------------------------


RU_TXT = "Он ушёл из дома рано утром, и никто не видел, куда он пошёл. " * 30
EN_TXT = "He left home early in the morning, and nobody saw where he went. " * 30


@pytest.mark.parametrize(
    ("text", "encoding", "kind", "lang", "folder"),
    [
        (LONG_FI, "utf-8", "text", "fi", INBOX_NAME),
        (RU_TXT, "cp1251", "book", "ru", BOOKS_NAME),
        (EN_TXT, "utf-8", "book", "en", BOOKS_NAME),
    ],
    ids=["fi", "ru", "en"],
)
async def test_a_txt_is_a_text_if_finnish_else_a_book(
    routed, session_factory, text, encoding, kind, lang, folder
):
    [reply] = await routed.upload(text, encoding=encoding)

    [book] = await _books(session_factory)
    assert (book.kind, book.source_lang) == (kind, lang)
    assert await _folder_name(session_factory, book.folder_id) == folder
    if kind == "text":
        assert reply.text == f"📄 Сохранила «{LONG_FI_TITLE}» во Входящие"
        assert parse_qs(urlsplit(_buttons(reply)[0].web_app.url).query)["id"] == [book.id]
    else:
        assert "Перевести на финский?" in reply.text
    routed.translator.wake.assert_not_called()


# --- the old button ---------------------------------------------------


async def test_the_old_add_button_answers_with_the_hint(routed, session_factory):
    [reply] = await routed.send("💬 Добавить")

    assert reply.text == SEND_TEXT_HINT
    assert reply.reply_markup == MAIN_KEYBOARD
    routed.check.assert_not_awaited()
    assert await _books(session_factory) == []


# --- logs ------------------------------------------------------------------------------


async def test_the_users_text_never_reaches_the_log(routed, caplog):
    caplog.set_level(logging.DEBUG)

    await routed.send(LONG_FI)
    [breakdown] = await routed.send("talossa")
    await routed.tap(_buttons(breakdown)[0].callback_data)
    [phrase] = await routed.send("Asun Helsingissä")
    for button in _buttons(phrase):
        await routed.tap(button.callback_data)
    [question] = await routed.send(LONG_EN)
    await routed.tap(_buttons(question)[0].callback_data)
    await routed.upload(LONG_FI.replace("lunta", "vettä"))

    # update_received.detail is the middleware's DEBUG-only preview of an
    # update (logging_config's policy: never on at INFO, the production level).
    # Our own loggers at every level, third parties at INFO and up
    # (aiosqlite's DEBUG lines echo SQL parameters - never on in production).
    lines = [
        r.getMessage()
        for r in caplog.records
        if "event=update_received.detail" not in r.getMessage()
        and (r.name.startswith(("kielikaveri", "finn_cards")) or r.levelno >= logging.INFO)
    ]
    assert any("event=texts.create" in line for line in lines)
    assert any("event=texts.chat_card status=saved" in line for line in lines)
    secrets = [
        "Huomenna",
        "lunta",
        "vettä",
        "talossa",
        "talo",
        "asua",
        "Asun",
        "Helsing",
        "translate it",
        "test message",
        LONG_FI_TITLE,
        "дом",
    ]
    for line in lines:
        for secret in secrets:
            assert secret not in line, (secret, line)


# --- Russian: instructions (Т4) --------------------------------------------------------


@pytest.fixture
def instruct(monkeypatch):
    """Sets the model's answer to the next instruction."""

    def set_answer(**fields):
        monkeypatch.setitem(INSTRUCTION, "answer", answer(**fields))

    return set_answer


async def test_how_to_say_answers_with_pluses_into_common(routed, session_factory, monkeypatch):
    monkeypatch.setitem(INSTRUCTION, "answer", AT_HOME)

    [reply] = await routed.send("как сказать по-фински «я дома»?")

    assert reply.text.startswith("🇫🇮 Olen talossa.\nОбратно: Я в доме.\n• talossa - talo: дом")
    labels = [b.text for b in _buttons(reply)]
    assert labels == ["➕ Olen talossa.", "➕ talo", "➕ Mä oon himas."]

    [saved] = await routed.tap(_buttons(reply)[1].callback_data)

    assert saved.text == "➕ «talo» - в колоде «Общая»."
    assert await _notes(session_factory) == [("talo", "substantiivi", "word", "Общая")]


async def test_move_puts_the_latest_text_into_the_folder(routed, session_factory, instruct):
    await routed.send(LONG_FI)
    [book] = await _books(session_factory)
    async with session_factory() as session:
        session.add(Folder(user_id=1, name="YKI"))
        await session.commit()
    instruct(kind=TEXT_ACTION, action=MOVE, folder="yki")

    [reply] = await routed.send("положи в папку yki")

    assert reply.text == f"📁 «{LONG_FI_TITLE}» - в папке «YKI»."
    assert parse_qs(urlsplit(_buttons(reply)[0].web_app.url).query)["id"] == [book.id]
    [book] = await _books(session_factory)
    assert await _folder_name(session_factory, book.folder_id) == "YKI"


@pytest.mark.parametrize("yes", [True, False], ids=["create", "decline"])
async def test_a_missing_folder_is_created_only_on_yes(routed, session_factory, instruct, yes):
    await routed.send(LONG_FI)
    instruct(kind=TEXT_ACTION, action=MOVE, folder="Kela")

    [question] = await routed.send("положи в папку Kela")
    create, decline = _buttons(question)
    [reply] = await routed.tap((create if yes else decline).callback_data)

    assert question.text == "Папки «Kela» нет. Создать?"
    [book] = await _books(session_factory)
    folder = await _folder_name(session_factory, book.folder_id)
    if yes:
        assert (reply.text, folder) == (f"📁 «{LONG_FI_TITLE}» - в папке «Kela».", "Kela")
    else:
        assert (reply.text, folder) == ("Хорошо, не переношу.", INBOX_NAME)
    # The button is spent either way.
    assert await routed.tap(create.callback_data) == []


async def test_rename_names_the_latest_text(routed, session_factory, instruct):
    await routed.send(LONG_FI)
    instruct(kind=TEXT_ACTION, action=RENAME, title="Погода")

    [reply] = await routed.send("назови Погода")

    assert reply.text == "✏️ Назвала текст «Погода»."
    [book] = await _books(session_factory)
    assert book.title == "Погода"


async def test_append_joins_the_latest_text_to_the_one_before(routed, session_factory, instruct):
    await routed.send(LONG_FI)
    second = "Illalla sataa vettä ja tuulee kovasti meren rannalla."
    await routed.send(second)
    instruct(kind=TEXT_ACTION, action=APPEND)

    [reply] = await routed.send("это продолжение")

    [book] = await _books(session_factory)
    assert reply.text == f"🔗 Дописала к тексту «{book.title}»."
    async with session_factory() as session:
        [chapter] = (await session.scalars(select(BookChapter))).all()
    assert chapter.fi_paragraphs == [*LONG_FI.split("\n"), second]


async def test_without_a_recent_text_it_asks_which_of_three(routed, session_factory, instruct):
    for n in range(4):
        await routed.send(f"Tämä on minun tekstini numero {n} ja se on pitkä.")
    async with session_factory() as session:
        # All stored an hour ago: none is "the last text" any more.
        old = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)
        await session.execute(update(Book).values(created_at=old))
        await session.commit()
    instruct(kind=TEXT_ACTION, action=RENAME, title="Третий")

    [question] = await routed.send("назови Третий")

    assert question.text == "К какому тексту?"
    picks = _buttons(question)
    assert len(picks) == 3
    [reply] = await routed.tap(picks[2].callback_data)
    assert reply.text == "✏️ Назвала текст «Третий»."
    assert sorted(b.title for b in await _books(session_factory)).count("Третий") == 1


async def test_a_txt_caption_acts_on_that_file(routed, session_factory, instruct):
    await routed.upload(LONG_FI)
    await routed.send("Illalla sataa vettä ja tuulee kovasti meren rannalla.")
    instruct(kind=TEXT_ACTION, action=RENAME, title="Из файла")

    # The same file again: the stored one, not the newest text, is meant.
    replies = await routed.upload(LONG_FI, caption="назови Из файла")

    assert replies[-1].text == "✏️ Назвала текст «Из файла»."
    first, newest = sorted(await _books(session_factory), key=lambda b: b.created_at)
    assert (first.title, newest.title) == ("Из файла", LONG_FI_TITLE)


@pytest.mark.parametrize("data", ["instr:pick:000000000000:0", "instr:mk:000000000000"])
async def test_a_stale_instruction_button_alerts(routed, data):
    sent_before = len(routed.telegram.sent)

    assert await routed.tap(data) == []
    [alert] = routed.telegram.sent[sent_before:]
    assert (alert.text, alert.show_alert) == (bot_texts.STALE_TEXT, True)


async def test_without_openai_an_instruction_says_so(routed, session_factory):
    routed.settings["value"] = make_settings(openai_api_key="", reader_url=READER_URL)

    [reply] = await routed.send(RUSSIAN)

    assert reply.text == "Ответить не могу - не настроен OpenAI."
    assert routed.fake.requests == []


async def test_an_instructions_text_never_reaches_the_log(routed, caplog, monkeypatch):
    caplog.set_level(logging.DEBUG)
    await routed.send(LONG_FI)
    monkeypatch.setitem(INSTRUCTION, "answer", AT_HOME)
    [reply] = await routed.send("как сказать «я дома»")
    for button in _buttons(reply):
        await routed.tap(button.callback_data)
    monkeypatch.setitem(INSTRUCTION, "answer", answer(kind=TEXT_ACTION, action=MOVE, folder="Kela"))
    [question] = await routed.send("положи в папку Kela")
    await routed.tap(_buttons(question)[0].callback_data)

    lines = [
        r.getMessage()
        for r in caplog.records
        if "event=update_received.detail" not in r.getMessage()
        and (r.name.startswith(("kielikaveri", "finn_cards")) or r.levelno >= logging.INFO)
    ]
    assert any(
        "event=instructions.text_action action=move_to_folder done=True" in line for line in lines
    )
    assert any("event=texts.chat_card status=saved" in line for line in lines)
    for line in lines:
        for secret in ("дома", "Kela", "talo", "Olen", "himas", "Обратно", LONG_FI_TITLE):
            assert secret not in line, (secret, line)
