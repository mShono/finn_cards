"""Texts and folders (plan 2026-11-20-kirjakaveri-reader, "П11", Т1) through
the API: the contract of /api/folders and /api/texts (texts_core itself is in
tests/test_texts_core.py), the lookup, phrases and ➕ in a Finnish text. The
translator's guards against a text are in tests/test_books.py, the folders
migration in tests/test_migrations.py. The FST is real; OpenAI is a fake
answering by schema name."""

import asyncio
import json
import logging
from unittest.mock import MagicMock

import pytest
from aiohttp.test_utils import TestClient, TestServer
from bot_helpers import make_settings
from reader_helpers import FakeOpenAI, build_app
from sqlalchemy import func, select
from test_reader import OWNER, STRANGER, TOKEN, header
from test_reader_lookup import (
    make_book,
)

from kielikaveri import texts_core
from kielikaveri.db.books import (
    queue_chapter,
    store_book,
)
from kielikaveri.db.folders import BOOKS_NAME, INBOX_NAME
from kielikaveri.db.models import (
    Book,
    BookChapter,
    Deck,
    Folder,
    LookupCache,
    Note,
)
from kielikaveri.reader.app import LOOKUP_CLIENT, make_app
from kielikaveri.reader.excerpt import EXCERPT_SCHEMA_NAME
from kielikaveri.reader.fi_lookup import FI_LOOKUP_SCHEMA_NAME
from kielikaveri.reader.fi_phrase import FI_PHRASE_SCHEMA_NAME
from kielikaveri.texts_core import TITLE_SCHEMA_NAME
from kielikaveri.translate.chapters import split_book

TEXT = (
    "Hän asuu Helsingissä. Hän on opettaja.\n"
    "\n"
    "Kalle tuli kotiin myöhään illalla.\n"
    "Talo on vanha ja kaunis xyzzyqwerty."
)
# words(paragraph 0): Hän asuu Helsingissä Hän on opettaja
ASUU, OPETTAJA = 1, 5
SENTENCE_RU = {
    "Hän asuu Helsingissä.": "Она живёт в Хельсинки.",
    "Hän on opettaja.": "Она учительница.",
}
WORDS = {
    "asuu": {
        "lemma": "asua",
        "pos": "verbi",
        "form_ru": "3 л. ед. ч. наст. вр., „живёт“",
        "translation_ru": "жить",
        "puhekieli": None,
    },
    "opettaja": {
        "lemma": "opettaja",
        "pos": "substantiivi",
        "form_ru": "номинатив ед. ч.",
        "translation_ru": "учитель",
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


def _word(surface, lemma, translation, is_proper=False) -> dict:
    return {
        "surface": surface,
        "lemma": lemma,
        "form_ru": "форма",
        "translation_ru": translation,
        "is_proper": is_proper,
    }


def _phrase(translation, words) -> dict:
    return {
        "is_idiom": False,
        "phrase_fi": "",
        "translation_ru": translation,
        "words": words,
        "note_ru": "",
        "suggestion": None,
    }


PHRASES = {
    "asuu Helsingissä": _phrase(
        "живёт в Хельсинки",
        [_word("asuu", "asua", "живёт"), _word("Helsingissä", "Helsinki", "в Хельсинки", True)],
    ),
    # 10.9: a name opening the sentence keeps its capital.
    "Kalle tuli": _phrase(
        "Калле пришёл", [_word("Kalle", "Kalle", "Калле", True), _word("tuli", "tulla", "пришёл")]
    ),
    # 10.9: a lemma the FST does not give - its variants, no ⚠️.
    "tuli kotiin": _phrase(
        "пришёл домой", [_word("tuli", "tulia", "пришёл"), _word("kotiin", "koti", "домой")]
    ),
}
SENTENCE_RU["Kalle tuli kotiin myöhään illalla."] = "Калле пришёл домой поздно вечером."


def _plain(marked: str) -> str:
    return marked.replace("⟦", "").replace("⟧", "")


def _fi_answer(table: dict, key: str):
    """A fi lookup or phrase answer; sentence_ru too when the schema asks for it."""

    def answer(p: dict) -> dict:
        result = dict(table[p[key]])
        if "sentence_ru" in p["_request"]["text"]["format"]["schema"]["properties"]:
            result["sentence_ru"] = SENTENCE_RU[_plain(p["sentence_fi"])]
        return result

    return answer


def texts_openai(title: str | Exception = "Жизнь в Хельсинки") -> FakeOpenAI:
    """The fi lookup and phrase, the excerpt and the title, by schema name;
    `title` is the title's answer, or the error the title call raises."""

    def name_the_text(p: dict) -> dict:
        if isinstance(title, Exception):
            raise title
        return {"title": title}

    return FakeOpenAI(
        {
            TITLE_SCHEMA_NAME: name_the_text,
            EXCERPT_SCHEMA_NAME: lambda p: {
                "fragment_fi": p["sentence_fi"],
                "fragment_ru": p["original_ru"],
            },
            FI_LOOKUP_SCHEMA_NAME: _fi_answer(WORDS, "word"),
            FI_PHRASE_SCHEMA_NAME: _fi_answer(PHRASES, "phrase"),
        },
        usage=(200, 30),
    )


@pytest.fixture
def fake():
    return texts_openai()


@pytest.fixture
async def client(session_factory, fake, tmp_path):
    async with TestClient(TestServer(build_app(session_factory, tmp_path, client=fake))) as client:
        yield client


async def new_text(client, text=TEXT, **extra) -> dict:
    response = await client.post("/api/texts", json={"text": text, **extra}, headers=header())
    assert response.status == 200, await response.text()
    return await response.json()


async def folders(client, **kwargs) -> list[dict]:
    response = await client.get("/api/folders", headers=header(**kwargs))
    assert response.status == 200
    return (await response.json())["folders"]


async def new_folder(client, name) -> dict:
    response = await client.post("/api/folders", json={"name": name}, headers=header())
    assert response.status == 200, await response.text()
    return (await response.json())["folder"]


async def stranger_text(session_factory) -> str:
    made, _ = await texts_core.create_text(session_factory, STRANGER, "Muu teksti on tässä.")
    return made["id"]


# --- creating a text ------------------------------------------------------------------


async def test_a_text_is_created_in_the_inbox_and_again_is_a_duplicate(client, fake):
    data = await new_text(client)
    text = data["text"]
    assert data["duplicate"] is False
    assert (text["kind"], text["source_lang"]) == ("text", "fi")
    assert text["title"] == "Жизнь в Хельсинки"
    assert [c["status"] for c in text["chapters"]] == ["done"]
    [inbox] = [f for f in await folders(client) if f["is_inbox"]]
    assert inbox["name"] == INBOX_NAME
    assert (text["folder_id"], inbox["texts"]) == (inbox["id"], 1)

    again = await new_text(client, text=TEXT + "\n\n")
    assert again["duplicate"] is True
    assert again["text"]["id"] == text["id"]
    assert len(fake.calls(TITLE_SCHEMA_NAME)) == 1


async def test_a_text_into_a_folder(client):
    folder = await new_folder(client, "YKI")
    text = (await new_text(client, folder_id=folder["id"]))["text"]
    assert text["folder_id"] == folder["id"]


# --- the translator never touches a text (the db side: tests/test_books.py) -------------


async def test_opening_a_text_in_the_reader_does_not_wake_the_translator(
    session_factory, fake, tmp_path
):
    translator = MagicMock()
    settings = make_settings(bot_token=TOKEN, whitelist_user_ids=str(OWNER))
    app = make_app(session_factory, settings, translator)
    app[LOOKUP_CLIENT] = fake
    async with TestClient(TestServer(app)) as client:
        text = (await new_text(client))["text"]
        response = await client.get(f"/api/chapters/{text['chapters'][0]['id']}", headers=header())
        assert response.status == 200
        book = (await response.json())["book"]
    assert book["kind"] == "text"
    assert book["source_lang"] == "fi"
    assert book["folder_id"] == text["folder_id"]
    translator.wake.assert_not_called()


# --- folders --------------------------------------------------------------------------


async def test_new_books_go_to_the_books_folder(session_factory, client):
    text = "Kirja\n\n1\n\nТекст.\n\n2\n\nТекст."
    async with session_factory() as session:
        book = await store_book(session, OWNER, "Kirja", text, split_book(text))
        await session.commit()
        folder = await session.get(Folder, book.folder_id)
        assert folder.name == BOOKS_NAME
        assert book.kind == "book"
    names = [f["name"] for f in await folders(client)]
    assert names == [INBOX_NAME, BOOKS_NAME]


async def test_folder_create_rename_delete(client, session_factory):
    folder = await new_folder(client, "  YKI  ")
    assert folder["name"] == "YKI"
    assert folder["is_inbox"] is False
    text = (await new_text(client, folder_id=folder["id"]))["text"]

    response = await client.patch(
        f"/api/folders/{folder['id']}", json={"name": "YKI 2"}, headers=header()
    )
    assert response.status == 200
    assert (await response.json())["folder"]["name"] == "YKI 2"

    response = await client.delete(f"/api/folders/{folder['id']}", headers=header())
    assert response.status == 200
    assert (await response.json()) == {"moved": 1}
    [inbox] = await folders(client)
    assert inbox["is_inbox"] and inbox["texts"] == 1
    response = await client.get(f"/api/texts/{text['id']}", headers=header())
    assert (await response.json())["text"]["folder_id"] == inbox["id"]


# --- someone else's ---------------------------------------------------------------------


async def test_someone_elses_folders_and_texts_are_404(client, session_factory):
    other_text = await stranger_text(session_factory)
    async with session_factory() as session:
        other_folder = (await session.get(Book, other_text)).folder_id
    mine = (await new_text(client))["text"]
    for method, path, body in [
        ("get", f"/api/folders/{other_folder}/texts", None),
        ("patch", f"/api/folders/{other_folder}", {"name": "x"}),
        ("delete", f"/api/folders/{other_folder}", None),
        ("get", f"/api/texts/{other_text}", None),
        ("patch", f"/api/texts/{other_text}", {"title": "x"}),
        ("delete", f"/api/texts/{other_text}", None),
        ("get", f"/api/texts/{other_text}/paragraphs", None),
        ("put", f"/api/texts/{other_text}/paragraphs", {"paragraphs": ["Hei."]}),
        ("patch", f"/api/texts/{mine['id']}", {"folder_id": other_folder}),
        ("post", "/api/texts", {"text": "Uusi teksti.", "folder_id": other_folder}),
        ("get", "/api/texts/nope", None),
    ]:
        kwargs = {"headers": header()}
        if body is not None:
            kwargs["json"] = body
        response = await getattr(client, method)(path, **kwargs)
        assert response.status == 404, (method, path)
    async with session_factory() as session:
        assert (await session.get(Book, other_text)) is not None
        assert (await session.get(Book, mine["id"])).folder_id == mine["folder_id"]


async def test_reading_someone_elses_text_is_404(client, fake, session_factory):
    made, _ = await texts_core.create_text(session_factory, STRANGER, TEXT)
    chapter_id = made["chapters"][0]["id"]
    word = {"chapter_id": chapter_id, "paragraph": 0, "token": ASUU}
    phrase = {"chapter_id": chapter_id, "paragraph": 0, "start": 1, "end": 2}
    for path, body in [
        ("/api/lookup", word),
        ("/api/lemma", word),
        ("/api/tts", word),
        ("/api/cards", word),
        ("/api/phrase", phrase),
        ("/api/phrase/cards", phrase),
        ("/api/phrase/tts", phrase),
    ]:
        response = await client.post(path, json=body, headers=header())
        assert response.status == 404, path
    assert (await client.get(f"/api/chapters/{chapter_id}", headers=header())).status == 404
    assert fake.requests == []
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(Note)) == 0


async def test_a_folder_deleted_while_the_title_is_made_is_404(session_factory, tmp_path):
    fake = texts_openai()
    app = build_app(session_factory, tmp_path, client=fake)
    async with TestClient(TestServer(app)) as client:
        folder = await new_folder(client, "YKI")
        create = fake._create

        async def delete_first(**kwargs):
            if kwargs["text"]["format"]["name"] == TITLE_SCHEMA_NAME:
                await texts_core.delete_folder(session_factory, OWNER, folder["id"])
            return await create(**kwargs)

        fake.responses.create = delete_first
        response = await client.post(
            "/api/texts", json={"text": TEXT, "folder_id": folder["id"]}, headers=header()
        )
        assert response.status == 404
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(Book)) == 0


async def test_a_text_deleted_during_a_plus_is_404(session_factory, tmp_path):
    fake = texts_openai()
    app = build_app(session_factory, tmp_path, client=fake)
    async with TestClient(TestServer(app)) as client:
        text = (await new_text(client))["text"]
        create = fake._create

        async def delete_first(**kwargs):
            if kwargs["text"]["format"]["name"] == FI_LOOKUP_SCHEMA_NAME:
                await texts_core.delete_text(session_factory, OWNER, text["id"])
            return await create(**kwargs)

        fake.responses.create = delete_first
        response = await plus_word(client, text["chapters"][0]["id"], ASUU)
        assert response.status == 404
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(Note)) == 0


async def test_texts_api_needs_init_data(client):
    assert (await client.get("/api/folders")).status == 401
    assert (await client.post("/api/texts", json={"text": "Hei."})).status == 401


# --- a text's edits ---------------------------------------------------------------------


async def test_rename_move_and_delete_a_text(client, session_factory):
    text = (await new_text(client))["text"]
    folder = await new_folder(client, "YKI")
    response = await client.patch(
        f"/api/texts/{text['id']}",
        json={"title": " Uusi  nimi ", "folder_id": folder["id"]},
        headers=header(),
    )
    moved = (await response.json())["text"]
    assert moved["title"] == "Uusi nimi"
    assert moved["folder_id"] == folder["id"]

    assert (await client.delete(f"/api/texts/{text['id']}", headers=header())).status == 204
    assert (await client.delete(f"/api/texts/{text['id']}", headers=header())).status == 404
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(BookChapter)) == 0


async def test_a_texts_paragraphs_are_read_and_saved_in_place(client):
    text = (await new_text(client))["text"]
    chapter_id = text["chapters"][0]["id"]

    response = await client.get(f"/api/texts/{text['id']}/paragraphs", headers=header())
    data = await response.json()
    assert len(data["paragraphs"]) == 3
    edited = [*data["paragraphs"][:2], "Talo on vanha ja kaunis."]
    response = await client.put(
        f"/api/texts/{text['id']}/paragraphs", json={"paragraphs": edited}, headers=header()
    )
    assert response.status == 200
    assert (await response.json())["text"]["chapters"][0]["id"] == chapter_id


async def test_bad_requests_get_their_status_and_reason(client, session_factory):
    """texts_core's errors as the API's contract: 400 (not a string), 413
    (the body), 422 and 409 with a reason."""
    text = (await new_text(client))["text"]
    await new_folder(client, "YKI")
    [inbox] = [f for f in await folders(client) if f["is_inbox"]]
    book_id, _, second = await make_book(session_factory)
    async with session_factory() as session:
        await queue_chapter(session, second)
        await session.commit()
    texts, folder_path, text_path = "/api/texts", "/api/folders", f"/api/texts/{text['id']}"
    for method, path, body, status, reason in [
        ("post", texts, {"text": "   \n  "}, 422, "empty"),
        ("post", texts, {"text": "sana " * 25_000}, 422, "too_long"),
        ("post", texts, {"text": "ä" * 300_000}, 413, None),
        ("post", folder_path, {"name": "YKI"}, 409, "duplicate_name"),
        ("post", folder_path, {"name": "x" * 65}, 422, "bad_name"),
        ("post", folder_path, {"name": 5}, 400, None),
        ("patch", f"{folder_path}/{inbox['id']}", {"name": "Muu"}, 409, "inbox"),
        ("delete", f"{folder_path}/{inbox['id']}", None, 409, "inbox"),
        ("patch", text_path, {}, 400, None),
        ("patch", text_path, {"title": 1}, 400, None),
        ("patch", text_path, {"title": "x" * 129}, 422, "bad_name"),
        ("put", f"{text_path}/paragraphs", {"paragraphs": ["", " "]}, 422, "empty"),
        ("get", f"/api/texts/{book_id}/paragraphs", None, 409, "not_text"),
        ("delete", f"/api/texts/{book_id}", None, 409, "translating"),
    ]:
        kwargs = {"headers": header()}
        if body is not None:
            kwargs["json"] = body
        response = await getattr(client, method)(path, **kwargs)
        assert response.status == status, (method, path, body)
        if reason is not None:
            assert (await response.json())["reason"] == reason, (method, path)
    async with session_factory() as session:
        assert await session.get(Book, book_id) is not None


# --- lookup and phrases in a Finnish text -----------------------------------------------


def word_body(chapter_id, token, paragraph=0) -> dict:
    return {"chapter_id": chapter_id, "paragraph": paragraph, "token": token}


async def plus_word(client, chapter_id, token):
    return await client.post("/api/cards", json=word_body(chapter_id, token), headers=header())


async def test_lookup_translates_the_sentence_once(client, fake):
    chapter_id = (await new_text(client))["text"]["chapters"][0]["id"]
    response = await client.post("/api/lookup", json=word_body(chapter_id, ASUU), headers=header())
    assert response.status == 200
    data = await response.json()
    assert data["lemma"] == "asua"
    assert data["sentence_ru"] == "Она живёт в Хельсинки."
    assert data["in_deck"] is False
    [first] = fake.calls(FI_LOOKUP_SCHEMA_NAME)
    payload = json.loads(first["input"])
    assert payload["paragraph_fi"] == "Hän asuu Helsingissä. Hän on opettaja."
    assert payload["sentence_fi"] == "Hän ⟦asuu⟧ Helsingissä."
    assert "sentence_ru" in first["text"]["format"]["schema"]["required"]

    # Another word of the same sentence: its translation comes from the cache.
    response = await client.post("/api/lookup", json=word_body(chapter_id, 2), headers=header())
    assert (await response.json())["sentence_ru"] == "Она живёт в Хельсинки."
    second = fake.calls(FI_LOOKUP_SCHEMA_NAME)[1]
    assert "sentence_ru" not in second["text"]["format"]["schema"]["properties"]

    # A word of the next sentence gets its own.
    response = await client.post(
        "/api/lookup", json=word_body(chapter_id, OPETTAJA), headers=header()
    )
    assert (await response.json())["sentence_ru"] == "Она учительница."


async def test_a_phrase_takes_the_cached_sentence(client, fake, session_factory):
    chapter_id = (await new_text(client))["text"]["chapters"][0]["id"]
    await client.post("/api/lookup", json=word_body(chapter_id, ASUU), headers=header())
    phrase = {"chapter_id": chapter_id, "paragraph": 0, "start": 1, "end": 2}
    response = await client.post("/api/phrase", json=phrase, headers=header())
    assert response.status == 200, await response.text()
    data = await response.json()
    assert data["sentence_ru"] == "Она живёт в Хельсинки."
    assert data["phrase_fi"] == "asuu Helsingissä"
    [call] = fake.calls(FI_PHRASE_SCHEMA_NAME)
    assert "sentence_ru" not in call["text"]["format"]["schema"]["properties"]
    assert "source_sentences" not in call["text"]["format"]["schema"]["properties"]

    response = await client.post("/api/phrase/cards", json=phrase, headers=header())
    assert response.status == 200
    assert (await response.json())["deck"] == INBOX_NAME
    async with session_factory() as session:
        note = await session.scalar(select(Note).where(Note.kind == "pattern"))
        assert note.example_ru == "Она живёт в Хельсинки."
        assert note.example_fi == "Hän asuu Helsingissä."


async def phrase_answer(client, chapter_id, paragraph, start, end) -> dict:
    body = {"chapter_id": chapter_id, "paragraph": paragraph, "start": start, "end": end}
    response = await client.post("/api/phrase", json=body, headers=header())
    assert response.status == 200, await response.text()
    return await response.json()


async def test_a_phrase_in_a_text_takes_the_fsts_lemmas_as_in_a_book(client, fake):
    """fi_phrase's own request and answer go through phrase.finish (10.9):
    the model is shown the FST's lemmas and may mark a name, a name opening
    the sentence keeps its capital, a lemma not of the FST shows its
    variants without a warning. The rules themselves: test_reader_phrase."""
    chapter_id = (await new_text(client))["text"]["chapters"][0]["id"]

    named = await phrase_answer(client, chapter_id, 1, 0, 1)
    varied = await phrase_answer(client, chapter_id, 1, 1, 2)

    first = fake.calls(FI_PHRASE_SCHEMA_NAME)[0]
    marked = json.loads(first["input"])["marked_words"]
    assert [w["fi"] for w in marked] == ["Kalle", "tuli"]
    assert "Kalle" in marked[0]["fst_lemmas"] and "kalle" in marked[0]["fst_lemmas"]
    assert marked[1]["fst_lemmas"] == ["tulla", "tuli"]
    schema = first["text"]["format"]["schema"]
    assert "is_proper" in schema["properties"]["words"]["items"]["properties"]
    assert named["phrase_fi"] == "Kalle tuli"
    assert "is_proper" not in named["words"][0]
    assert [w["lemma"] for w in varied["words"]] == ["tulla / tuli", "koti"]
    assert varied["unknown_words"] == []
    assert varied["sentence_ru"] == "Калле пришёл домой поздно вечером."


async def test_a_book_lookup_is_unchanged(session_factory, tmp_path):
    from test_reader_cards import TALOSSA
    from test_reader_cards import cards_openai as BookFake
    from test_reader_lookup import SOURCE

    _, chapter_id, _ = await make_book(session_factory)
    fake = BookFake()
    async with TestClient(TestServer(build_app(session_factory, tmp_path, client=fake))) as client:
        response = await client.post(
            "/api/lookup", json=word_body(chapter_id, TALOSSA), headers=header()
        )
        assert response.status == 200
        # The original's sentence, not a translation.
        assert (await response.json())["sentence_ru"] == SOURCE[0].split(" Павловка")[0]
    assert fake.calls(FI_LOOKUP_SCHEMA_NAME) == []


async def test_without_openai_lookup_is_503_and_creating_works(session_factory, fake, tmp_path):
    app = build_app(session_factory, tmp_path, client=fake, openai_api_key="")
    async with TestClient(TestServer(app)) as client:
        text = (await new_text(client))["text"]
        chapter_id = text["chapters"][0]["id"]
        for path, body in [
            ("/api/lookup", word_body(chapter_id, ASUU)),
            ("/api/cards", word_body(chapter_id, ASUU)),
            ("/api/phrase", {"chapter_id": chapter_id, "paragraph": 0, "start": 1, "end": 2}),
        ]:
            response = await client.post(path, json=body, headers=header())
            assert response.status == 503
            assert (await response.json()) == {"reason": "no_openai"}
    # The text is named by its first words, no call made.
    assert text["title"] == "Hän asuu Helsingissä Hän on opettaja …"
    assert fake.requests == []


# --- ➕: the folder's deck, not a chapter's ---------------------------------------------


async def deck_names(session_factory) -> dict[str, int]:
    async with session_factory() as session:
        rows = await session.execute(
            select(Deck.name, func.count(Note.id))
            .join(Note, Note.deck_id == Deck.id, isouter=True)
            .group_by(Deck.id)
        )
        return dict(rows.all())


async def test_plus_in_a_text_goes_to_the_folder_deck(client, session_factory):
    text = (await new_text(client))["text"]
    chapter_id = text["chapters"][0]["id"]
    response = await plus_word(client, chapter_id, ASUU)
    assert response.status == 200, await response.text()
    assert (await response.json())["deck"] == INBOX_NAME
    async with session_factory() as session:
        chapter_decks = await session.scalar(
            select(func.count()).select_from(Deck).where(Deck.chapter_id.is_not(None))
        )
        assert chapter_decks == 0
        note = await session.scalar(select(Note))
        assert note.example_ru == "Она живёт в Хельсинки."
    response = await client.post("/api/lookup", json=word_body(chapter_id, ASUU), headers=header())
    assert (await response.json())["in_deck"] is True
    [inbox] = await folders(client)
    assert inbox["deck_id"] is not None

    # Moved: what was added stays, a new ➕ goes to the new folder's deck.
    folder = await new_folder(client, "YKI")
    await client.patch(
        f"/api/texts/{text['id']}", json={"folder_id": folder["id"]}, headers=header()
    )
    response = await client.post("/api/lookup", json=word_body(chapter_id, ASUU), headers=header())
    assert (await response.json())["in_deck"] is False
    response = await plus_word(client, chapter_id, OPETTAJA)
    assert (await response.json())["deck"] == "YKI"
    assert await deck_names(session_factory) == {INBOX_NAME: 1, "YKI": 1}

    # Renaming the folder renames its deck; deleting it keeps the deck.
    await client.patch(f"/api/folders/{folder['id']}", json={"name": "YKI B1"}, headers=header())
    await client.delete(f"/api/folders/{folder['id']}", headers=header())
    assert await deck_names(session_factory) == {INBOX_NAME: 1, "YKI B1": 1}


async def test_plus_in_a_book_still_goes_to_the_chapter_deck(session_factory, tmp_path):
    from test_reader_cards import TALOSSA
    from test_reader_cards import cards_openai as BookFake

    _, chapter_id, _ = await make_book(session_factory)
    app = build_app(session_factory, tmp_path, client=BookFake())
    async with TestClient(TestServer(app)) as client:
        response = await plus_word(client, chapter_id, TALOSSA)
        assert response.status == 200
        assert (await response.json())["deck"] == "Kirja - гл.1"
    async with session_factory() as session:
        deck = await session.scalar(select(Deck))
        assert deck.chapter_id == chapter_id
        assert await session.scalar(select(func.count()).select_from(Folder.__table__)) == 1
        folder = await session.scalar(select(Folder))
        assert folder.deck_id is None


async def test_a_deleted_folder_deck_is_made_again(client, session_factory):
    chapter_id = (await new_text(client))["text"]["chapters"][0]["id"]
    await plus_word(client, chapter_id, ASUU)
    [inbox] = await folders(client)
    assert (await client.delete(f"/api/decks/{inbox['deck_id']}", headers=header())).status == 200
    response = await plus_word(client, chapter_id, OPETTAJA)
    assert response.status == 200
    [inbox_again] = await folders(client)
    assert inbox_again["deck_id"] not in (None, inbox["deck_id"])


async def test_concurrent_plus_makes_one_folder_deck(client, session_factory):
    chapter_id = (await new_text(client))["text"]["chapters"][0]["id"]
    responses = await asyncio.gather(
        plus_word(client, chapter_id, ASUU), plus_word(client, chapter_id, OPETTAJA)
    )
    assert [r.status for r in responses] == [200, 200]
    assert await deck_names(session_factory) == {INBOX_NAME: 2}


# --- logs -------------------------------------------------------------------------------


async def test_logs_never_carry_the_users_text(client, session_factory, caplog):
    caplog.set_level(logging.DEBUG)
    logging.getLogger("aiosqlite").setLevel(logging.INFO)
    text = (await new_text(client))["text"]
    chapter_id = text["chapters"][0]["id"]
    folder = await new_folder(client, "Salainen kansio")
    await client.post("/api/lookup", json=word_body(chapter_id, ASUU), headers=header())
    await plus_word(client, chapter_id, OPETTAJA)
    await client.post(
        "/api/phrase",
        json={"chapter_id": chapter_id, "paragraph": 0, "start": 1, "end": 2},
        headers=header(),
    )
    await client.put(
        f"/api/texts/{text['id']}/paragraphs",
        json={"paragraphs": ["Hän asuu Helsingissä. Hän on opettaja.", "Salaisuus täällä."]},
        headers=header(),
    )
    await client.patch(
        f"/api/texts/{text['id']}",
        json={"title": "Salainen nimi", "folder_id": folder["id"]},
        headers=header(),
    )
    logged = caplog.text
    assert "event=texts.create" in logged
    assert "event=reader.lookup_fi" in logged
    for piece in [
        "Helsingissä",
        "opettaja",
        "Kalle",
        "asua",
        "Хельсинки",
        "Жизнь",
        "Salai",
        "учитель",
    ]:
        assert piece not in logged, piece


async def test_sentence_cache_rows_go_with_the_text(client, session_factory):
    text = (await new_text(client))["text"]
    chapter_id = text["chapters"][0]["id"]
    await client.post("/api/lookup", json=word_body(chapter_id, ASUU), headers=header())
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(LookupCache)) == 2
    await client.delete(f"/api/texts/{text['id']}", headers=header())
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(LookupCache)) == 0
