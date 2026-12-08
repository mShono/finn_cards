"""texts_core without the server (plan 2026-11-20-kirjakaveri-reader, "П11",
Т1): creating a text, folders, orphans, editing paragraphs and the errors
the API turns into 404/409/422. The FST is real; the title's OpenAI is the
shared FakeOpenAI. The API's contract is in tests/test_texts.py."""

import logging

import pytest
from bot_helpers import make_breaker
from reader_helpers import FakeOpenAI
from sqlalchemy import func, select, update

from kielikaveri import texts_core
from kielikaveri.db.books import queue_chapter, store_book
from kielikaveri.db.folders import BOOKS_NAME, INBOX_NAME
from kielikaveri.db.models import Book, BookChapter, ChapterStatus, Deck, Folder, Note, NoteKind
from kielikaveri.texts_core import (
    TITLE_SCHEMA_NAME,
    BadInputError,
    ConflictError,
    NotFoundError,
)
from kielikaveri.translate.chapters import split_book

OWNER, STRANGER = 1, 2
TEXT = (
    "Hän asuu Helsingissä. Hän on opettaja.\n"
    "\n"
    "Kalle tuli kotiin myöhään illalla.\n"
    "Talo on vanha ja kaunis xyzzyqwerty."
)
FALLBACK = "Hän asuu Helsingissä Hän on opettaja …"
# 12 paragraphs of ~4 700 chars: two chapters (MAX_CHAPTER_CHARS).
LONG = "\n".join(["Hän asuu Helsingissä ja käy töissä joka päivä. " * 100] * 12)
BOOK_TEXT = "Kirja\n\n1\n\nТекст.\n\n2\n\nТекст."


def titled(answer) -> FakeOpenAI:
    """The title's client: `answer` is the title, or the error it raises."""

    def name_the_text(_payload: dict) -> dict:
        if isinstance(answer, Exception):
            raise answer
        return {"title": answer}

    return FakeOpenAI({TITLE_SCHEMA_NAME: name_the_text})


def maker(fake: FakeOpenAI):
    return texts_core.title_maker(fake, make_breaker(), "m")


async def create(session_factory, text=TEXT, user_id=OWNER, **kwargs) -> dict:
    made, _duplicate = await texts_core.create_text(session_factory, user_id, text, **kwargs)
    return made


async def chapter_rows(session_factory, book_id) -> list[BookChapter]:
    async with session_factory() as session:
        return list(
            (
                await session.scalars(
                    select(BookChapter)
                    .where(BookChapter.book_id == book_id)
                    .order_by(BookChapter.number)
                )
            ).all()
        )


async def stored_book(session_factory, user_id=OWNER) -> str:
    async with session_factory() as session:
        book = await store_book(session, user_id, "Kirja", BOOK_TEXT, split_book(BOOK_TEXT))
        await session.commit()
        return book.id


# --- create_text ---------------------------------------------------------------------


async def test_a_text_is_stored_done_in_finnish_in_the_inbox(session_factory):
    fake = titled("Жизнь в Хельсинки")

    made, duplicate = await texts_core.create_text(
        session_factory, OWNER, TEXT, make_title=maker(fake)
    )

    assert duplicate is False
    assert (made["kind"], made["source_lang"], made["title"]) == ("text", "fi", "Жизнь в Хельсинки")
    [chapter] = await chapter_rows(session_factory, made["id"])
    assert chapter.status is ChapterStatus.done
    assert chapter.fi_paragraphs == [
        "Hän asuu Helsingissä. Hän on opettaja.",
        "Kalle tuli kotiin myöhään illalla.",
        "Talo on vanha ja kaunis xyzzyqwerty.",
    ]
    assert chapter.source_paragraphs == []
    # Unknown to the FST: flagged; the name mid-sentence is not.
    assert chapter.fst_flags == {"2": ["xyzzyqwerty"]}
    async with session_factory() as session:
        assert (await session.get(Folder, made["folder_id"])).name == INBOX_NAME
    assert len(fake.calls(TITLE_SCHEMA_NAME)) == 1


async def test_the_same_text_again_is_the_stored_one_wherever_it_lies(session_factory):
    fake = titled("Nimi")
    first = await create(session_factory, make_title=maker(fake))
    folder = (await texts_core.create_folder(session_factory, OWNER, "YKI"))["folder"]
    await texts_core.update_text(session_factory, OWNER, first["id"], folder_id=folder["id"])

    again, duplicate = await texts_core.create_text(
        session_factory, OWNER, TEXT + "\n\n", make_title=maker(fake)
    )

    assert duplicate is True
    assert (again["id"], again["folder_id"]) == (first["id"], folder["id"])
    # Not named twice; another user's same text is their own.
    assert len(fake.calls(TITLE_SCHEMA_NAME)) == 1
    assert (await create(session_factory, user_id=STRANGER))["id"] != first["id"]


@pytest.mark.parametrize(
    "answer",
    [None, RuntimeError("Hän asuu Helsingissä"), "", "x" * 61],
    ids=["no_openai", "error", "empty", "too_long"],
)
async def test_without_a_usable_model_title_the_title_is_the_first_words(
    session_factory, answer, caplog
):
    caplog.set_level(logging.DEBUG)
    logging.getLogger("aiosqlite").setLevel(logging.INFO)
    title_maker = None if answer is None else maker(titled(answer))

    made = await create(session_factory, make_title=title_maker)

    assert made["title"] == FALLBACK
    # The error's message may quote the text: only its class is logged.
    assert "Helsingissä" not in caplog.text


def test_the_fallback_title_is_short():
    assert texts_core.fallback_title(["Kela maksaa."]) == "Kela maksaa"
    assert texts_core.fallback_title(["Lentokenttäbussiaikataulu" * 4]).endswith(" …")
    assert texts_core.fallback_title(["!!!"]) == "Текст"


async def test_a_long_text_is_cut_into_chapters(session_factory):
    made = await create(session_factory, LONG)

    assert [c["number"] for c in made["chapters"]] == [1, 2]


@pytest.mark.parametrize(
    ("text", "reason"),
    [("   \n  ", "empty"), ("... !!!", "empty"), ("sana " * 25_000, "too_long")],
)
async def test_a_bad_text_is_refused_with_its_reason(session_factory, text, reason):
    with pytest.raises(BadInputError) as error:
        await create(session_factory, text)
    assert error.value.reason == reason


async def test_a_text_into_someone_elses_folder_is_not_found(session_factory):
    theirs = (await texts_core.create_folder(session_factory, STRANGER, "YKI"))["folder"]

    with pytest.raises(NotFoundError):
        await create(session_factory, folder_id=theirs["id"])
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(Book)) == 0


# --- folders -------------------------------------------------------------------------


def test_folder_names_are_trimmed_and_bounded():
    assert texts_core.clean_folder_name("  YKI \n B1 ") == "YKI B1"
    assert texts_core.clean_folder_name("x" * 64) == "x" * 64
    for bad in ["", "   ", "x" * 65]:
        with pytest.raises(BadInputError):
            texts_core.clean_folder_name(bad)


async def test_a_folder_name_is_unique_per_user(session_factory):
    await texts_core.create_folder(session_factory, OWNER, "YKI")
    other = (await texts_core.create_folder(session_factory, OWNER, "Muu"))["folder"]
    await texts_core.create_folder(session_factory, STRANGER, "YKI")

    with pytest.raises(ConflictError) as created:
        await texts_core.create_folder(session_factory, OWNER, "YKI")
    with pytest.raises(ConflictError) as renamed:
        await texts_core.rename_folder(session_factory, OWNER, other["id"], "YKI")
    assert created.value.reason == renamed.value.reason == "duplicate_name"


async def test_renaming_a_folder_renames_its_deck(session_factory):
    folder = (await texts_core.create_folder(session_factory, OWNER, "YKI"))["folder"]
    async with session_factory() as session:
        deck = Deck(user_id=OWNER, name="YKI")
        session.add(deck)
        await session.flush()
        (await session.get(Folder, folder["id"])).deck_id = deck.id
        await session.commit()

    renamed = await texts_core.rename_folder(session_factory, OWNER, folder["id"], " YKI  B1 ")

    assert renamed["folder"]["name"] == "YKI B1"
    async with session_factory() as session:
        assert (await session.get(Deck, deck.id)).name == "YKI B1"


async def test_the_inbox_can_be_neither_renamed_nor_deleted(session_factory):
    [inbox] = (await texts_core.list_folders(session_factory, OWNER))["folders"]

    for call in (
        texts_core.rename_folder(session_factory, OWNER, inbox["id"], "Muu"),
        texts_core.delete_folder(session_factory, OWNER, inbox["id"]),
    ):
        with pytest.raises(ConflictError) as error:
            await call
        assert error.value.reason == "inbox"


async def test_deleting_a_folder_moves_its_texts_to_the_inbox_and_keeps_its_deck(
    session_factory,
):
    folder = (await texts_core.create_folder(session_factory, OWNER, "YKI"))["folder"]
    made = await create(session_factory, folder_id=folder["id"])
    async with session_factory() as session:
        deck = Deck(user_id=OWNER, name="YKI")
        session.add(deck)
        await session.flush()
        (await session.get(Folder, folder["id"])).deck_id = deck.id
        await session.commit()

    assert await texts_core.delete_folder(session_factory, OWNER, folder["id"]) == {"moved": 1}

    text = (await texts_core.get_text(session_factory, OWNER, made["id"]))["text"]
    async with session_factory() as session:
        assert (await session.get(Folder, text["folder_id"])).name == INBOX_NAME
        assert await session.get(Folder, folder["id"]) is None
        assert await session.get(Deck, deck.id) is not None
    with pytest.raises(NotFoundError):
        await texts_core.delete_folder(session_factory, OWNER, folder["id"])


async def test_rows_without_a_folder_are_placed_by_kind(session_factory):
    async with session_factory() as session:
        session.add_all(
            Book(
                user_id=OWNER,
                title=kind,
                source_lang=lang,
                source_hash=kind,
                front_matter=[],
                kind=kind,
            )
            for kind, lang in (("book", "ru"), ("text", "fi"))
        )
        await session.commit()

    listed = (await texts_core.list_folders(session_factory, OWNER))["folders"]

    # The inbox first, then the rest by creation.
    assert [(f["name"], f["texts"]) for f in listed] == [(INBOX_NAME, 1), (BOOKS_NAME, 1)]
    async with session_factory() as session:
        assert await texts_core.place_orphans(session, OWNER) == 0


async def test_a_folder_lists_its_texts_and_books_newest_first(session_factory):
    book_id = await stored_book(session_factory)
    async with session_factory() as session:
        books_folder = (await session.get(Book, book_id)).folder_id
    made = await create(session_factory, folder_id=books_folder)

    listed = await texts_core.folder_texts(session_factory, OWNER, books_folder)

    assert listed["folder"]["texts"] == 2
    assert [(t["id"], len(t["chapters"])) for t in listed["texts"]] == [
        (made["id"], 1),
        (book_id, 2),
    ]


# --- a text's paragraphs -------------------------------------------------------------


async def test_saving_paragraphs_recounts_flags_and_keeps_chapters_and_cards(session_factory):
    made = await create(session_factory)
    [before] = await chapter_rows(session_factory, made["id"])
    async with session_factory() as session:
        deck = Deck(user_id=OWNER, name=INBOX_NAME)
        session.add(deck)
        await session.flush()
        session.add(
            Note(
                user_id=OWNER,
                lemma="asua",
                translation_ru="жить",
                example_fi="Hän asuu Helsingissä.",
                example_ru="Она живёт в Хельсинки.",
                kind=NoteKind.word,
                deck_id=deck.id,
                meta={},
            )
        )
        await session.commit()
    paragraphs = (await texts_core.text_paragraphs(session_factory, OWNER, made["id"]))[
        "paragraphs"
    ]
    assert len(paragraphs) == 3

    edited = [*paragraphs[:2], "Talo on vanha ja kaunis.\nUusi rivi qqqzzzxx."]
    saved = await texts_core.save_paragraphs(session_factory, OWNER, made["id"], edited)

    assert saved["text"]["chapters"][0]["id"] == before.id
    [after] = await chapter_rows(session_factory, made["id"])
    assert after.fi_paragraphs[2:] == ["Talo on vanha ja kaunis.", "Uusi rivi qqqzzzxx."]
    assert after.fst_flags == {"3": ["qqqzzzxx"]}
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(Note)) == 1


async def test_saving_paragraphs_adds_and_drops_chapters_by_number(session_factory):
    made = await create(session_factory)
    [first] = await chapter_rows(session_factory, made["id"])

    await texts_core.save_paragraphs(session_factory, OWNER, made["id"], LONG.split("\n"))
    grown = await chapter_rows(session_factory, made["id"])
    await texts_core.save_paragraphs(session_factory, OWNER, made["id"], ["Hei."])
    shrunk = await chapter_rows(session_factory, made["id"])

    assert len(grown) == 2
    assert grown[0].id == first.id
    assert [(c.id, c.fi_paragraphs) for c in shrunk] == [(first.id, ["Hei."])]
    with pytest.raises(BadInputError):
        await texts_core.save_paragraphs(session_factory, OWNER, made["id"], ["", " "])


async def test_a_book_has_no_paragraphs_to_edit(session_factory):
    book_id = await stored_book(session_factory)

    for call in (
        texts_core.text_paragraphs(session_factory, OWNER, book_id),
        texts_core.save_paragraphs(session_factory, OWNER, book_id, ["Hei."]),
    ):
        with pytest.raises(ConflictError) as error:
            await call
        assert error.value.reason == "not_text"


async def test_a_book_in_translation_is_not_deleted_and_an_unstarted_one_is(session_factory):
    busy = await stored_book(session_factory)
    [first, _second] = await chapter_rows(session_factory, busy)
    async with session_factory() as session:
        assert await queue_chapter(session, first.id)
        await session.commit()

    with pytest.raises(ConflictError) as error:
        await texts_core.delete_text(session_factory, OWNER, busy)
    assert error.value.reason == "translating"
    assert len(await chapter_rows(session_factory, busy)) == 2

    async with session_factory() as session:
        await session.execute(update(BookChapter).values(status=ChapterStatus.pending))
        await session.commit()
    await texts_core.delete_text(session_factory, OWNER, busy)
    assert await chapter_rows(session_factory, busy) == []
