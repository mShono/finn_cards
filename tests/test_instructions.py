"""Russian instructions without the bot (plan 2026-11-20-kirjakaveri-reader,
"П11", Т4): instructions.py - the model's answer checked, its lemmas the
FST's, the reply and its ➕ - and texts_core's operations on a text
(latest, move by a folder's name, append to the previous). The FST is real;
OpenAI is the shared FakeOpenAI. The bot's routing is in test_bot_texts."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from bot_helpers import make_breaker
from reader_helpers import FakeOpenAI
from sqlalchemy import select

from kielikaveri import instructions, texts_core
from kielikaveri.cards_save import SaveStatus, Usage
from kielikaveri.db.books import store_book
from kielikaveri.db.models import Book, BookChapter, Deck, Folder, Note
from kielikaveri.instructions import (
    APPEND,
    CHECK,
    GRAMMAR,
    HOW_TO_SAY,
    INTENT_SCHEMA,
    INTENT_SCHEMA_NAME,
    MOVE,
    RENAME,
    TEXT_ACTION,
    UNCLEAR,
    UNCLEAR_TEXT,
)
from kielikaveri.reader.lookup import LookupFailedError
from kielikaveri.texts_core import ConflictError, NoFolderError, NotFoundError
from kielikaveri.translate.chapters import split_book

OWNER, STRANGER = 1, 2
FIRST = "Hän asuu Helsingissä.\nHän on opettaja."
SECOND = "Kalle tuli kotiin myöhään illalla."


def answer(**fields) -> dict:
    """A full answer of the schema: `fields` over empty ones."""
    return {
        "kind": UNCLEAR,
        "action": None,
        "folder": None,
        "title": None,
        "reply_ru": "",
        "variants": [],
        "corrected_fi": None,
        "errors": [],
        "to_learn": [],
        **fields,
    }


def word(surface, lemma, pos="substantiivi", form_ru="", translation_ru="") -> dict:
    return {
        "surface": surface,
        "lemma": lemma,
        "pos": pos,
        "form_ru": form_ru,
        "translation_ru": translation_ru,
    }


AT_HOME = answer(
    kind=HOW_TO_SAY,
    reply_ru="Второй - разговорный.",
    variants=[
        {
            "fi": "Olen talossa.",
            "back_ru": "Я в доме.",
            # A lemma made up by the model: the FST's is "talo".
            "words": [word("talossa", "talos", translation_ru="дом")],
        },
        {"fi": "Mä oon himas.", "back_ru": "Я дома.", "words": []},
    ],
)


def _all_objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for value in node.values():
            yield from _all_objects(value)
    elif isinstance(node, list):
        for value in node:
            yield from _all_objects(value)


async def parsed(raw: dict):
    return await asyncio.to_thread(instructions.parse, raw)


# --- the model's call -------------------------------------------------------------------


def test_the_schema_is_strict():
    # OpenAI's strict mode refuses an object with an optional or extra key.
    for node in _all_objects(INTENT_SCHEMA):
        assert node["additionalProperties"] is False
        assert set(node["required"]) == set(node["properties"])


async def test_ask_sends_the_message_strict_through_the_breaker():
    fake = FakeOpenAI({INTENT_SCHEMA_NAME: lambda p: answer(kind=GRAMMAR, reply_ru="Ответ.")})
    breaker = make_breaker()
    usage = Usage()

    raw = await instructions.ask(fake, breaker, "m", "почему talossa?", usage)

    [request] = fake.requests
    assert request["input"] == "почему talossa?"
    assert request["text"]["format"]["strict"] is True
    assert raw["reply_ru"] == "Ответ."
    assert breaker.passed == 1
    assert (usage.input, usage.output) == (300, 40)


async def test_ask_refuses_an_answer_off_the_schema():
    fake = FakeOpenAI({INTENT_SCHEMA_NAME: lambda p: {}}, text='{"kind": "grammar"}')

    with pytest.raises(LookupFailedError):
        await instructions.ask(fake, make_breaker(), "m", "что?", Usage())


# --- the answer checked -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "action", "argument"),
    [
        (answer(kind=TEXT_ACTION, action=MOVE, folder="«YKI»"), MOVE, "YKI"),
        (answer(kind=TEXT_ACTION, action=RENAME, title="Письмо из Kela"), RENAME, "Письмо из Kela"),
        (answer(kind=TEXT_ACTION, action=APPEND), APPEND, ""),
    ],
)
async def test_a_text_action_keeps_its_argument(raw, action, argument):
    result = await parsed(raw)

    assert (result.kind, result.action, result.argument) == (TEXT_ACTION, action, argument)


@pytest.mark.parametrize(
    "raw",
    [
        answer(kind=TEXT_ACTION, action=MOVE, folder="  "),
        answer(kind=TEXT_ACTION, action=RENAME, title=None),
        answer(kind=TEXT_ACTION, action=None),
        answer(kind=HOW_TO_SAY, variants=[{"fi": " ", "back_ru": "", "words": []}]),
        answer(kind=CHECK, corrected_fi=""),
        answer(kind=GRAMMAR, reply_ru=""),
    ],
)
async def test_an_answer_that_does_not_hold_together_is_unclear(raw):
    # Never an action on a guess: no folder named, no title, no Finnish.
    result = await parsed(raw)

    assert (result.kind, result.reply) == (UNCLEAR, UNCLEAR_TEXT)


async def test_how_to_say_shows_the_fsts_lemma_not_the_models():
    text, pluses = instructions.render(await parsed(AT_HOME))

    assert text.splitlines() == [
        "🇫🇮 Olen talossa.",
        "Обратно: Я в доме.",
        "• talossa - talo: дом",
        "",
        "🇫🇮 Mä oon himas.",
        "Обратно: Я дома.",
        "",
        "Второй - разговорный.",
    ]
    # ➕ on each variant as an expression and on each word, by the FST's lemma.
    assert [(p.label, p.candidate["kind"], p.candidate["lemma"]) for p in pluses] == [
        ("Olen talossa.", "pattern", "Olen talossa"),
        ("talo", "word", "talo"),
        ("Mä oon himas.", "pattern", "Mä oon himas"),
    ]
    assert pluses[1].candidate["surface_fi"] == "talossa"


async def test_a_word_the_fst_does_not_know_is_flagged():
    raw = answer(
        kind=HOW_TO_SAY,
        variants=[{"fi": "Xyzzyqwerty", "back_ru": "?", "words": [word("Xyzzyqwerty", "xyz")]}],
    )

    text, _pluses = instructions.render(await parsed(raw))

    assert "• Xyzzyqwerty ⚠️" in text.splitlines()
    assert text.endswith(instructions.NOT_IN_DICTIONARY_HINT)


async def test_check_shows_the_correction_the_errors_and_words_to_learn():
    raw = answer(
        kind=CHECK,
        corrected_fi="Asun Helsingissä.",
        errors=[{"wrong": "Helsinkissä", "right": "Helsingissä", "explanation_ru": "чередование"}],
        to_learn=[word("Asun", "asua", "verbi", "1 л. ед. ч.", "жить")],
    )

    text, pluses = instructions.render(await parsed(raw))

    assert text.splitlines() == [
        "✅ Asun Helsingissä.",
        "",
        "• Helsinkissä → Helsingissä: чередование",
        "",
        "Стоит выучить:",
        "• Asun - asua: 1 л. ед. ч., жить",
    ]
    [plus] = pluses
    assert (plus.label, plus.context) == ("asua", "Asun Helsingissä.")


async def test_a_long_answer_fits_one_telegram_message():
    raw = answer(kind=CHECK, corrected_fi="Talo. " * 600, reply_ru="Хорошо. " * 600)

    text, _pluses = instructions.render(await parsed(raw))

    assert len(text) <= 4096


# --- ➕ into "Общая" --------------------------------------------------------------------


async def test_a_plus_saves_into_common_once(session_factory):
    _text, pluses = instructions.render(await parsed(AT_HOME))
    fake = FakeOpenAI({})
    async with session_factory() as session:
        # Not the first deck: ➕ goes to "Общая" all the same.
        session.add(Deck(user_id=OWNER, name="YKI"))
        await session.commit()

    async def save(plus):
        return await instructions.save_in_common(
            session_factory, fake, make_breaker(), "m", OWNER, plus.candidate, plus.context
        )

    (saved, deck), (again, _deck) = await save(pluses[1]), await save(pluses[1])

    assert (saved.status, saved.lemma, deck) == (SaveStatus.saved, "talo", "Общая")
    assert again.status is SaveStatus.duplicate
    async with session_factory() as session:
        [note] = (await session.scalars(select(Note))).all()
        assert (await session.get(Deck, note.deck_id)).name == "Общая"
    # The FST settled the lemma and the forms: no model call.
    assert fake.requests == []


# --- texts_core: the target and the operations -----------------------------------------


async def make_text(session_factory, text=FIRST, user_id=OWNER) -> str:
    made, _duplicate = await texts_core.create_text(session_factory, user_id, text)
    return made["id"]


async def test_latest_text_is_the_newest_within_thirty_minutes(session_factory):
    await make_text(session_factory)
    newest = await make_text(session_factory, SECOND)
    now = datetime.now(UTC)

    found = await texts_core.latest_text(session_factory, OWNER, now)
    stale = await texts_core.latest_text(session_factory, OWNER, now + timedelta(minutes=31))
    strangers = await texts_core.latest_text(session_factory, STRANGER, now)

    assert found["id"] == newest
    assert (stale, strangers) == (None, None)


async def test_recent_texts_are_the_three_newest(session_factory):
    ids = [await make_text(session_factory, f"Teksti numero {n} on tässä.") for n in range(4)]

    recent = await texts_core.recent_texts(session_factory, OWNER)

    assert [t["id"] for t in recent] == ids[:0:-1]


async def test_move_finds_the_folder_by_its_spoken_name(session_factory):
    text_id = await make_text(session_factory)
    await texts_core.create_folder(session_factory, OWNER, "YKI")

    yki = await texts_core.move_to_folder_named(session_factory, OWNER, text_id, "yki")
    inbox = await texts_core.move_to_folder_named(session_factory, OWNER, text_id, "входящие")

    assert yki["folder"]["name"] == "YKI"
    assert inbox["folder"]["name"] == "📥 Входящие"
    assert inbox["text"]["folder_id"] == inbox["folder"]["id"]


async def test_move_to_a_missing_folder_asks_then_creates_it(session_factory):
    text_id = await make_text(session_factory)

    with pytest.raises(NoFolderError):
        await texts_core.move_to_folder_named(session_factory, OWNER, text_id, "Kela")
    moved = await texts_core.move_to_folder_named(
        session_factory, OWNER, text_id, "Kela", create=True
    )

    assert moved["folder"]["name"] == "Kela"
    assert moved["text"]["folder_id"] == moved["folder"]["id"]


async def test_move_never_reaches_another_users_text_or_folder(session_factory):
    strangers_text = await make_text(session_factory, user_id=STRANGER)
    await texts_core.create_folder(session_factory, STRANGER, "Salainen")
    text_id = await make_text(session_factory, SECOND)

    with pytest.raises(NotFoundError):
        await texts_core.move_to_folder_named(session_factory, OWNER, strangers_text, "YKI")
    # The stranger's folder of that name is not ours: a new one would be made.
    with pytest.raises(NoFolderError):
        await texts_core.move_to_folder_named(session_factory, OWNER, text_id, "Salainen")


async def test_append_moves_the_paragraphs_and_deletes_the_text(session_factory):
    previous = await make_text(session_factory)
    text_id = await make_text(session_factory, SECOND)

    body = await texts_core.append_to_previous(session_factory, OWNER, text_id)

    assert body["text"]["id"] == previous
    async with session_factory() as session:
        assert await session.get(Book, text_id) is None
        [chapter] = (
            await session.scalars(select(BookChapter).where(BookChapter.book_id == previous))
        ).all()
    assert chapter.fi_paragraphs == [*FIRST.split("\n"), SECOND]


async def test_append_keeps_the_cards(session_factory):
    previous = await make_text(session_factory)
    text_id = await make_text(session_factory, SECOND)
    async with session_factory() as session:
        folder = await session.scalar(select(Folder).where(Folder.user_id == OWNER))
        deck = Deck(user_id=OWNER, name=folder.name)
        session.add(deck)
        await session.flush()
        session.add(
            Note(
                user_id=OWNER,
                deck_id=deck.id,
                lemma="koti",
                kind="word",
                pos="substantiivi",
                translation_ru="дом",
                example_fi=SECOND,
                example_ru="",
                meta={},
            )
        )
        await session.commit()

    await texts_core.append_to_previous(session_factory, OWNER, text_id)

    async with session_factory() as session:
        assert [n.lemma for n in (await session.scalars(select(Note))).all()] == ["koti"]
        assert await session.get(Book, previous) is not None


@pytest.mark.parametrize("case", ["book", "first", "stranger"])
async def test_append_is_refused(session_factory, case):
    if case == "book":
        await make_text(session_factory)
        async with session_factory() as session:
            text = "Kirja\n\n1\n\nТекст.\n\n2\n\nТекст."
            book = await store_book(session, OWNER, "Kirja", text, split_book(text))
            await session.commit()
            target, error, reason = book.id, ConflictError, "not_text"
    elif case == "first":
        target, error, reason = await make_text(session_factory), ConflictError, "no_previous"
    else:
        await make_text(session_factory)
        target, error, reason = await make_text(session_factory, SECOND, STRANGER), None, None

    with pytest.raises(error or NotFoundError) as caught:
        await texts_core.append_to_previous(session_factory, OWNER, target)

    if reason:
        assert caught.value.reason == reason
