"""Texts and folders (plan 2026-11-20-kirjakaveri-reader, "П11", Т1):
texts_core through /api/folders and /api/texts, the lookup, phrases and ➕
in a Finnish text, and the translator's guards against ever touching one.
The FST is real; OpenAI is a fake answering by schema name."""

# The database fixture comes from test_reader_lookup.
# ruff: noqa: F811

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp.test_utils import TestClient, TestServer
from alembic.config import Config
from bot_helpers import make_breaker, make_settings
from sqlalchemy import create_engine, func, inspect, select, update
from sqlalchemy import text as sql
from test_reader import OWNER, STRANGER, TOKEN, header
from test_reader_lookup import (
    make_book,
    session_factory,  # noqa: F401 - the fixture
)

from alembic import command
from kielikaveri import texts_core
from kielikaveri.db.books import (
    claim_next,
    mark_opened,
    queue_chapter,
    reset_interrupted,
    store_book,
)
from kielikaveri.db.folders import BOOKS_NAME, INBOX_NAME
from kielikaveri.db.models import (
    Book,
    BookChapter,
    ChapterStatus,
    Deck,
    Folder,
    LookupCache,
    Note,
)
from kielikaveri.reader.app import LOOKUP_CLIENT, TTS_CLIENT, make_app
from kielikaveri.reader.excerpt import EXCERPT_SCHEMA_NAME
from kielikaveri.reader.fi_lookup import FI_LOOKUP_SCHEMA_NAME
from kielikaveri.reader.fi_phrase import FI_PHRASE_SCHEMA_NAME
from kielikaveri.texts_core import TITLE_SCHEMA_NAME
from kielikaveri.translate.chapters import split_book
from kielikaveri.translate.worker import Translator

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


def _response(payload: dict):
    return SimpleNamespace(
        output_text=json.dumps(payload, ensure_ascii=False),
        output=[],
        usage=SimpleNamespace(input_tokens=200, output_tokens=30, total_tokens=230),
    )


def _plain(marked: str) -> str:
    return marked.replace("⟦", "").replace("⟧", "")


class FakeOpenAI:
    """The fi lookup and phrase, the excerpt and the title, by schema name."""

    def __init__(self, title: str | Exception = "Жизнь в Хельсинки"):
        self.title = title
        self.requests: list[dict] = []
        self.responses = SimpleNamespace(create=self._create)
        self.models = SimpleNamespace(retrieve=AsyncMock())
        self.close = AsyncMock()

    def calls(self, name: str) -> list[dict]:
        return [r for r in self.requests if r["text"]["format"]["name"] == name]

    async def _create(self, **kwargs):
        self.requests.append(kwargs)
        name = kwargs["text"]["format"]["name"]
        schema = kwargs["text"]["format"]["schema"]
        if name == TITLE_SCHEMA_NAME:
            if isinstance(self.title, Exception):
                raise self.title
            return _response({"title": self.title})
        payload = json.loads(kwargs["input"])
        if name == EXCERPT_SCHEMA_NAME:
            return _response(
                {"fragment_fi": payload["sentence_fi"], "fragment_ru": payload["original_ru"]}
            )
        sentence = _plain(payload["sentence_fi"])
        if name == FI_LOOKUP_SCHEMA_NAME:
            answer = dict(WORDS[payload["word"]])
        else:
            assert name == FI_PHRASE_SCHEMA_NAME, name
            answer = dict(PHRASES[payload["phrase"]])
        if "sentence_ru" in schema["properties"]:
            answer["sentence_ru"] = SENTENCE_RU[sentence]
        return _response(answer)


def build_app(session_factory, fake, tmp_path, **overrides):
    settings = make_settings(
        bot_token=TOKEN,
        whitelist_user_ids=str(OWNER),
        reader_tts_cache_dir=str(tmp_path / "tts"),
        **overrides,
    )
    app = make_app(session_factory, settings, MagicMock())
    app[LOOKUP_CLIENT] = fake
    tts = MagicMock()
    tts.close = AsyncMock()
    app[TTS_CLIENT] = tts
    return app


@pytest.fixture
def fake():
    return FakeOpenAI()


@pytest.fixture
async def client(session_factory, fake, tmp_path):
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path))) as client:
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


async def test_a_text_is_stored_done_in_finnish_in_the_inbox(client, fake, session_factory):
    data = await new_text(client)
    text = data["text"]
    assert data["duplicate"] is False
    assert text["kind"] == "text"
    assert text["source_lang"] == "fi"
    assert text["title"] == "Жизнь в Хельсинки"
    [chapter] = text["chapters"]
    assert chapter["status"] == "done"
    [inbox] = [f for f in await folders(client) if f["is_inbox"]]
    assert inbox["name"] == INBOX_NAME
    assert text["folder_id"] == inbox["id"]
    assert inbox["texts"] == 1
    async with session_factory() as session:
        row = await session.get(BookChapter, chapter["id"])
        assert row.fi_paragraphs == [
            "Hän asuu Helsingissä. Hän on opettaja.",
            "Kalle tuli kotiin myöhään illalla.",
            "Talo on vanha ja kaunis xyzzyqwerty.",
        ]
        assert row.source_paragraphs == []
        # Unknown to the FST: flagged; the name mid-sentence is not.
        assert row.fst_flags == {"2": ["xyzzyqwerty"]}
    assert len(fake.calls(TITLE_SCHEMA_NAME)) == 1


async def test_the_same_text_again_is_a_duplicate(client, fake):
    first = await new_text(client)
    second = await new_text(client, text=TEXT + "\n\n")
    assert second["duplicate"] is True
    assert second["text"]["id"] == first["text"]["id"]
    assert len(fake.calls(TITLE_SCHEMA_NAME)) == 1


async def test_without_openai_the_title_is_the_first_words(session_factory, fake, tmp_path):
    app = build_app(session_factory, fake, tmp_path, openai_api_key="")
    async with TestClient(TestServer(app)) as client:
        text = (await new_text(client))["text"]
    assert text["title"] == "Hän asuu Helsingissä Hän on opettaja …"
    assert fake.requests == []


@pytest.mark.parametrize("title", [RuntimeError("Hän asuu Helsingissä"), ""])
async def test_a_failed_title_falls_back(session_factory, tmp_path, title, caplog):
    caplog.set_level(logging.DEBUG)
    logging.getLogger("aiosqlite").setLevel(logging.INFO)
    fake = FakeOpenAI(title=title)
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path))) as client:
        text = (await new_text(client))["text"]
    assert text["title"].startswith("Hän asuu Helsingissä")
    assert "Helsingissä" not in caplog.text


async def test_a_long_text_is_cut_into_chapters(session_factory):
    paragraph = "Hän asuu Helsingissä ja käy töissä joka päivä. " * 100
    made, _ = await texts_core.create_text(session_factory, OWNER, "\n".join([paragraph] * 12))
    assert len(made["chapters"]) == 2
    assert [c["number"] for c in made["chapters"]] == [1, 2]


@pytest.mark.parametrize(
    ("text", "reason"),
    [("   \n  ", "empty"), ("... !!!", "empty"), ("sana " * 25_000, "too_long")],
)
async def test_bad_text_is_422(client, text, reason):
    response = await client.post("/api/texts", json={"text": text}, headers=header())
    assert response.status == 422
    assert (await response.json())["reason"] == reason


async def test_a_text_too_big_for_the_body_is_413(client):
    response = await client.post("/api/texts", json={"text": "ä" * 300_000}, headers=header())
    assert response.status == 413


async def test_a_text_into_a_folder(client):
    folder = await new_folder(client, "YKI")
    text = (await new_text(client, folder_id=folder["id"]))["text"]
    assert text["folder_id"] == folder["id"]


# --- the translator never touches a text ----------------------------------------------


async def test_a_text_is_never_queued_or_claimed(session_factory):
    made, _ = await texts_core.create_text(session_factory, OWNER, TEXT)
    chapter_id = made["chapters"][0]["id"]
    async with session_factory() as session:
        # Whatever the status says - even one a bug would set.
        for status in (ChapterStatus.pending, ChapterStatus.failed):
            await session.execute(
                update(BookChapter).where(BookChapter.id == chapter_id).values(status=status)
            )
            assert await queue_chapter(session, chapter_id) is False
        await session.execute(
            update(BookChapter)
            .where(BookChapter.id == chapter_id)
            .values(status=ChapterStatus.translating)
        )
        assert await reset_interrupted(session) == 0
        await session.execute(
            update(BookChapter)
            .where(BookChapter.id == chapter_id)
            .values(status=ChapterStatus.queued)
        )
        assert await claim_next(session) is None
        await session.commit()


async def test_opening_a_text_queues_nothing(session_factory):
    paragraph = "Hän asuu Helsingissä ja käy töissä joka päivä. " * 100
    made, _ = await texts_core.create_text(session_factory, OWNER, "\n".join([paragraph] * 12))
    first, second = made["chapters"]
    async with session_factory() as session:
        await session.execute(
            update(BookChapter)
            .where(BookChapter.id == second["id"])
            .values(status=ChapterStatus.pending)
        )
        chapter = await session.get(BookChapter, first["id"])
        assert await mark_opened(session, chapter) is None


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


async def test_the_worker_skips_a_text_it_was_handed(session_factory):
    made, _ = await texts_core.create_text(session_factory, OWNER, TEXT)
    chapter_id = made["chapters"][0]["id"]
    async with session_factory() as session:
        # As a bug elsewhere would leave it.
        await session.execute(
            update(BookChapter)
            .where(BookChapter.id == chapter_id)
            .values(status=ChapterStatus.translating)
        )
        await session.commit()
    client_factory = MagicMock()
    notify = AsyncMock()
    translator = Translator(session_factory, client_factory, "m", make_breaker(), notify)
    await translator.translate_one(chapter_id)
    client_factory.assert_not_called()
    notify.assert_not_called()
    async with session_factory() as session:
        chapter = await session.get(BookChapter, chapter_id)
        assert chapter.status is ChapterStatus.done
        assert chapter.fi_paragraphs[0].startswith("Hän asuu")


async def test_a_book_is_still_queued(session_factory):
    _, _, second = await make_book(session_factory)
    async with session_factory() as session:
        assert await queue_chapter(session, second) is True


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


async def test_rows_without_a_folder_are_placed(session_factory, client):
    async with session_factory() as session:
        session.add_all(
            [
                Book(
                    user_id=OWNER,
                    title="B",
                    source_lang="ru",
                    source_hash="b",
                    front_matter=[],
                    kind="book",
                ),
                Book(
                    user_id=OWNER,
                    title="T",
                    source_lang="fi",
                    source_hash="t",
                    front_matter=[],
                    kind="text",
                ),
            ]
        )
        await session.commit()
    listed = {f["name"]: f["texts"] for f in await folders(client)}
    assert listed == {INBOX_NAME: 1, BOOKS_NAME: 1}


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


async def test_folder_names(client):
    await new_folder(client, "YKI")
    response = await client.post("/api/folders", json={"name": "YKI"}, headers=header())
    assert response.status == 409
    assert (await response.json())["reason"] == "duplicate_name"
    for name in ["", "   ", "x" * 65]:
        response = await client.post("/api/folders", json={"name": name}, headers=header())
        assert response.status == 422
    response = await client.post("/api/folders", json={"name": 5}, headers=header())
    assert response.status == 400


async def test_the_inbox_cannot_be_renamed_or_deleted(client):
    [inbox] = await folders(client)
    response = await client.patch(
        f"/api/folders/{inbox['id']}", json={"name": "Muu"}, headers=header()
    )
    assert response.status == 409
    assert (await response.json())["reason"] == "inbox"
    response = await client.delete(f"/api/folders/{inbox['id']}", headers=header())
    assert response.status == 409


async def test_folder_texts_lists_texts_and_books(client, session_factory):
    text = "Kirja\n\n1\n\nТекст.\n\n2\n\nТекст."
    async with session_factory() as session:
        book = await store_book(session, OWNER, "Kirja", text, split_book(text))
        await session.commit()
        books_folder = book.folder_id
    made = (await new_text(client))["text"]
    await client.patch(
        f"/api/texts/{made['id']}", json={"folder_id": books_folder}, headers=header()
    )
    response = await client.get(f"/api/folders/{books_folder}/texts", headers=header())
    data = await response.json()
    assert data["folder"]["texts"] == 2
    assert [(t["kind"], len(t["chapters"])) for t in data["texts"]] == [("text", 1), ("book", 2)]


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
    fake = FakeOpenAI()
    app = build_app(session_factory, fake, tmp_path)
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
    fake = FakeOpenAI()
    app = build_app(session_factory, fake, tmp_path)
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
    for body in [{}, {"title": 1}]:
        response = await client.patch(f"/api/texts/{text['id']}", json=body, headers=header())
        assert response.status == 400
    response = await client.patch(
        f"/api/texts/{text['id']}", json={"title": "x" * 129}, headers=header()
    )
    assert response.status == 422

    assert (await client.delete(f"/api/texts/{text['id']}", headers=header())).status == 204
    assert (await client.delete(f"/api/texts/{text['id']}", headers=header())).status == 404
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(BookChapter)) == 0


async def test_a_book_in_translation_is_not_deleted(client, session_factory):
    book_id, _, second = await make_book(session_factory)
    async with session_factory() as session:
        await queue_chapter(session, second)
        await session.commit()
    response = await client.delete(f"/api/texts/{book_id}", headers=header())
    assert response.status == 409
    assert (await response.json())["reason"] == "translating"


async def test_editing_paragraphs_recounts_flags_and_keeps_cards(client, session_factory):
    text = (await new_text(client))["text"]
    chapter_id = text["chapters"][0]["id"]
    assert (await plus_word(client, chapter_id, ASUU)).status == 200

    response = await client.get(f"/api/texts/{text['id']}/paragraphs", headers=header())
    data = await response.json()
    assert len(data["paragraphs"]) == 3
    edited = [*data["paragraphs"][:2], "Talo on vanha ja kaunis.\nUusi rivi qqqzzzxx."]
    response = await client.put(
        f"/api/texts/{text['id']}/paragraphs", json={"paragraphs": edited}, headers=header()
    )
    assert response.status == 200
    assert (await response.json())["text"]["chapters"][0]["id"] == chapter_id
    async with session_factory() as session:
        chapter = await session.get(BookChapter, chapter_id)
        assert chapter.fi_paragraphs[2:] == ["Talo on vanha ja kaunis.", "Uusi rivi qqqzzzxx."]
        assert chapter.fst_flags == {"3": ["qqqzzzxx"]}
        assert await session.scalar(select(func.count()).select_from(Note)) == 1


async def test_a_book_has_no_paragraph_edit(client, session_factory):
    book_id, _, _ = await make_book(session_factory)
    response = await client.get(f"/api/texts/{book_id}/paragraphs", headers=header())
    assert response.status == 409
    assert (await response.json())["reason"] == "not_text"


async def test_empty_edit_is_422(client):
    text = (await new_text(client))["text"]
    response = await client.put(
        f"/api/texts/{text['id']}/paragraphs", json={"paragraphs": ["", " "]}, headers=header()
    )
    assert response.status == 422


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


async def test_a_phrase_shows_the_model_the_fst_lemmas(client, fake):
    chapter_id = (await new_text(client))["text"]["chapters"][0]["id"]
    await phrase_answer(client, chapter_id, 1, 0, 1)
    [call] = fake.calls(FI_PHRASE_SCHEMA_NAME)
    marked = json.loads(call["input"])["marked_words"]
    assert [w["fi"] for w in marked] == ["Kalle", "tuli"]
    assert "Kalle" in marked[0]["fst_lemmas"] and "kalle" in marked[0]["fst_lemmas"]
    assert marked[1]["fst_lemmas"] == ["tulla", "tuli"]
    schema = call["text"]["format"]["schema"]
    assert "is_proper" in schema["properties"]["words"]["items"]["properties"]


async def test_a_name_opening_the_sentence_keeps_its_capital(client):
    chapter_id = (await new_text(client))["text"]["chapters"][0]["id"]
    data = await phrase_answer(client, chapter_id, 1, 0, 1)
    assert data["phrase_fi"] == "Kalle tuli"
    assert "is_proper" not in data["words"][0]


async def test_a_lemma_not_from_the_fst_shows_its_variants_without_a_warning(client):
    chapter_id = (await new_text(client))["text"]["chapters"][0]["id"]
    data = await phrase_answer(client, chapter_id, 1, 1, 2)
    assert data["words"][0]["lemma"] == "tulla / tuli"
    assert data["words"][1]["lemma"] == "koti"
    assert data["unknown_words"] == []
    assert data["sentence_ru"] == "Калле пришёл домой поздно вечером."


async def test_a_book_lookup_is_unchanged(session_factory, tmp_path):
    from test_reader_cards import TALOSSA
    from test_reader_cards import FakeOpenAI as BookFake
    from test_reader_lookup import SOURCE

    _, chapter_id, _ = await make_book(session_factory)
    fake = BookFake()
    async with TestClient(TestServer(build_app(session_factory, fake, tmp_path))) as client:
        response = await client.post(
            "/api/lookup", json=word_body(chapter_id, TALOSSA), headers=header()
        )
        assert response.status == 200
        # The original's sentence, not a translation.
        assert (await response.json())["sentence_ru"] == SOURCE[0].split(" Павловка")[0]
    assert fake.calls(FI_LOOKUP_SCHEMA_NAME) == 0


async def test_without_openai_lookup_is_503_and_creating_works(session_factory, fake, tmp_path):
    app = build_app(session_factory, fake, tmp_path, openai_api_key="")
    async with TestClient(TestServer(app)) as client:
        chapter_id = (await new_text(client))["text"]["chapters"][0]["id"]
        for path, body in [
            ("/api/lookup", word_body(chapter_id, ASUU)),
            ("/api/cards", word_body(chapter_id, ASUU)),
            ("/api/phrase", {"chapter_id": chapter_id, "paragraph": 0, "start": 1, "end": 2}),
        ]:
            response = await client.post(path, json=body, headers=header())
            assert response.status == 503
            assert (await response.json()) == {"reason": "no_openai"}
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
    from test_reader_cards import FakeOpenAI as BookFake

    _, chapter_id, _ = await make_book(session_factory)
    app = build_app(session_factory, BookFake(), tmp_path)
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


# --- the migration ----------------------------------------------------------------------


def test_migration_puts_books_into_a_folder_and_back_without_losses(tmp_path, monkeypatch):
    """Upgrade on a DB with books, chapters and a chapter deck; the
    downgrade keeps them all. Synchronous: alembic/env.py runs asyncio.run()."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).parent.parent / "alembic"))
    config.set_main_option("sqlalchemy.url", f"sqlite+aiosqlite:///{tmp_path}/m.db")
    engine = create_engine(f"sqlite:///{tmp_path}/m.db")

    command.upgrade(config, "3f9a6c2e8b15")
    with engine.begin() as conn:
        conn.execute(sql("INSERT INTO users (id, created_at) VALUES (1, 0), (2, 0), (3, 0)"))
        for book, user in [("b1", 1), ("b2", 1), ("b3", 2)]:
            conn.execute(
                sql(
                    "INSERT INTO books (id, user_id, title, source_lang, source_hash, "
                    "front_matter, created_at) VALUES (:id, :u, 'T', 'ru', :id, '[]', 0)"
                ),
                {"id": book, "u": user},
            )
            conn.execute(
                sql(
                    "INSERT INTO chapters (id, book_id, number, title, source_paragraphs, "
                    "status) VALUES (:id, :b, 1, '1', '[]', 'done')"
                ),
                {"id": "c" + book, "b": book},
            )
        conn.execute(
            sql(
                "INSERT INTO decks (id, user_id, name, created_at, chapter_id) "
                "VALUES ('d1', 1, 'T - гл.1', 0, 'cb1')"
            )
        )

    command.upgrade(config, "head")
    with engine.connect() as conn:
        assert conn.execute(sql("SELECT DISTINCT kind FROM books")).scalars().all() == ["book"]
        rows = conn.execute(sql("SELECT user_id, name, id FROM folders ORDER BY user_id")).all()
        assert [(u, n) for u, n, _ in rows] == [(1, BOOKS_NAME), (2, BOOKS_NAME)]
        by_user = {u: i for u, _, i in rows}
        placed = dict(conn.execute(sql("SELECT id, folder_id FROM books")).all())
        assert placed == {"b1": by_user[1], "b2": by_user[1], "b3": by_user[2]}

    # What T1 adds on top: a Finnish text, a folder deck with a note and a card.
    with engine.begin() as conn:
        conn.execute(
            sql(
                "INSERT INTO books (id, user_id, title, source_lang, source_hash, front_matter, "
                "created_at, kind, folder_id) VALUES ('t1', 3, 'Teksti', 'fi', 't1', '[]', 0, "
                "'text', NULL)"
            )
        )
        conn.execute(
            sql(
                "INSERT INTO chapters (id, book_id, number, title, source_paragraphs, "
                "fi_paragraphs, status) VALUES ('ct1', 't1', 1, '', '[]', '[\"Hei.\"]', 'done')"
            )
        )
        conn.execute(
            sql("INSERT INTO decks (id, user_id, name, created_at) VALUES ('fd', 3, 'YKI', 0)")
        )
        conn.execute(
            sql(
                "INSERT INTO folders (id, user_id, name, deck_id, created_at) "
                "VALUES ('f3', 3, 'YKI', 'fd', 0)"
            )
        )
        conn.execute(sql("UPDATE books SET folder_id = 'f3' WHERE id = 't1'"))
        conn.execute(
            sql(
                "INSERT INTO notes (id, user_id, lemma, pos, translation_ru, example_fi, "
                "example_ru, kind, deck_id, meta, created_at) VALUES ('n1', 3, 'hei', NULL, "
                "'привет', 'Hei.', 'Привет.', 'word', 'fd', '{}', 0)"
            )
        )
        conn.execute(
            sql(
                "INSERT INTO cards (id, note_id, user_id, type, status, state, due, reps, "
                "lapses) VALUES ('k1', 'n1', 3, 'recognition', 'introduced', 'learning', 0, 0, 0)"
            )
        )

    command.downgrade(config, "3f9a6c2e8b15")
    with engine.connect() as conn:
        assert "folders" not in inspect(conn).get_table_names()
        columns = {c["name"] for c in inspect(conn).get_columns("books")}
        assert columns.isdisjoint({"kind", "folder_id"})
        assert conn.execute(sql("SELECT count(*) FROM books")).scalar() == 4
        assert conn.execute(sql("SELECT source_lang FROM books WHERE id = 't1'")).scalar() == "fi"
        assert conn.execute(sql("SELECT count(*) FROM chapters")).scalar() == 4
        assert conn.execute(sql("SELECT chapter_id FROM decks WHERE id = 'd1'")).scalar() == "cb1"
        assert conn.execute(sql("SELECT name FROM decks WHERE id = 'fd'")).scalar() == "YKI"
        assert conn.execute(sql("SELECT deck_id FROM notes WHERE id = 'n1'")).scalar() == "fd"
        assert conn.execute(sql("SELECT note_id FROM cards WHERE id = 'k1'")).scalar() == "n1"

    command.upgrade(config, "head")
    with engine.connect() as conn:
        # The text is a text again, without a folder (the folder list places
        # it into the inbox); user 3 has no books, so no "📚 Книги".
        row = conn.execute(sql("SELECT kind, folder_id FROM books WHERE id = 't1'")).one()
        assert tuple(row) == ("text", None)
        assert conn.execute(sql("SELECT count(*) FROM folders WHERE user_id = 3")).scalar() == 0
        assert conn.execute(sql("SELECT DISTINCT kind FROM books WHERE id != 't1'")).scalar() == (
            "book"
        )
    engine.dispose()
