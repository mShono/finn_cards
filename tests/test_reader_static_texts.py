"""Static checks on the reader's texts tab (plan 2026-11-20-kirjakaveri-reader,
"П11", stage Т1, "Контракт Т1"): the /api/folders* and /api/texts* calls and
their methods, "📄 Тексты" instead of "📖 Книги", ?screen=texts|text, the
new-text and edit screens, the folder's deck, the error texts, and the
popup's "перевод предложения" in a Finnish text."""

import re

import pytest
from test_reader_static import APP_JS, _calls, _routes, texts_merged
from test_reader_static_learn import STYLE_CSS, _const, _function

TEXTS_CALLS = {
    "/api/folders": {"GET", "POST"},
    "/api/folders/{}": {"PATCH", "DELETE"},
    "/api/folders/{}/texts": {"GET"},
    "/api/texts": {"POST"},
    "/api/texts/{}": {"GET", "PATCH", "DELETE"},
    "/api/texts/{}/paragraphs": {"GET", "PUT"},
}


# --- calls and routes ---------------------------------------------------------


def test_texts_calls_and_methods():
    calls = _calls()
    for path, methods in TEXTS_CALLS.items():
        assert calls.get(path) == methods, path
    # The old books list is not asked any more.
    assert "/api/books" not in calls


def test_texts_calls_are_routes_once_the_server_is_merged():
    routes = _routes()
    if not texts_merged(routes):
        pytest.skip("server routes (texts-core) not merged yet")
    for path, methods in TEXTS_CALLS.items():
        assert path in routes, path
        assert methods <= routes[path], (path, routes[path])


def test_ids_are_encoded():
    for path in re.findall(r"`api/(?:folders|texts)/[^`]*`", APP_JS):
        for value in re.findall(r"\$\{([^}]*)\}", path):
            assert value.startswith("encodeURIComponent("), (path, value)


def test_request_bodies_follow_the_contract():
    assert 'api("api/folders", { body: { name } })' in _function("newFolderBlock")
    assert '{ method: "PATCH", body: { name } }' in _function("renderFolder")
    assert '{ method: "DELETE" }' in _function("deleteFolder")
    assert 'api("api/texts", { body: { text: area.value, folder_id: folderId } })' in _function(
        "showNewText"
    )
    assert '{ method: "PATCH", body: { title } }' in _function("renameText")
    assert '{ method: "PATCH", body: { folder_id: folder.id } }' in _function("moveText")
    assert '{ method: "DELETE" }' in _function("deleteText")
    edit = _function("showTextEdit")
    assert "api(`api/texts/${encodeURIComponent(textId)}/paragraphs`)" in edit
    assert '{ method: "PUT", body: { paragraphs: textareaParagraphs(area.value) } }' in edit
    assert "api/texts/${encodeURIComponent(textId)}`" in _function("openTextById")
    assert "api(`api/folders/${encodeURIComponent(folderId)}/texts`)" in _function("showFolder")


# --- the tab and the address --------------------------------------------------


def test_texts_tab_replaces_books():
    switch = _function("switcher")
    assert 'tab("texts", "📄 Тексты", showTexts)' in switch
    assert "📖 Книги" not in APP_JS and "showBooks" not in APP_JS
    assert 'switcher("texts")' in _function("showTexts")
    assert "showTexts" in _function("showEnd") and '"📄 Тексты"' in _function("showEnd")


def test_screen_parameters():
    assert 'else if (screen === "text" && params.get("id")) openTextById(params.get("id"));' in (
        APP_JS
    )
    assert (
        'else if (screen === "texts" && params.get("folder")) showFolder(params.get("folder"));'
        in APP_JS
    )
    assert 'screen === "text-edit"' in APP_JS
    # ?screen=texts, the old ?screen=books and no screen: the texts tab.
    assert APP_JS.rstrip().endswith("else showTexts();")
    assert 'screen === "books"' not in APP_JS
    body = _function("openTextById")
    assert "(text.chapters || [])[0]" in body
    assert "showChapter(first.id, folderBack(text.folder_id))" in body
    assert "TEXT_GONE_TEXT" in body


# --- folders ------------------------------------------------------------------


def test_folder_list():
    body = _function("showTexts")
    assert 'api("api/folders")' in body
    # The server's order: "📥 Входящие" first.
    assert "for (const folder of folders)" in body and "sort(" not in body
    assert "textCount(folder.texts)" in body
    assert '"➕ Новый текст"' in body and "newFolderBlock(view)" in body
    assert 'plural(n, "текст", "текста", "текстов")' in _function("textCount")


def test_folder_menu_spares_the_inbox():
    body = _function("renderFolder")
    assert "if (!folder.is_inbox) {" in body
    block = body.split("if (!folder.is_inbox) {", 1)[1]
    assert '"✍️ Переименовать"' in block and '"🗑 Удалить папку"' in block
    assert '"📚 Учить колоду папки"' in body


def test_folder_deck_learning():
    body = _function("renderFolder")
    assert "if (!folder.deck_id) {" in body and "learnButton.disabled = true" in body
    assert "NO_FOLDER_DECK_TEXT" in body
    assert "в колоде папки пока нет карточек" in _const("NO_FOLDER_DECK_TEXT").lower()
    learn = _function("learnFolder")
    assert "learn.deckId = folder.deck_id" in learn and "learn.fromFolder = folder.id" in learn
    assert "showSides()" in learn
    assert "fromFolder ? () => showFolder(fromFolder)" in _function("showSides")
    assert "learn.fromFolder = null" in _function("showLearn")


def test_folder_delete_asks_first():
    body = _function("deleteFolder")
    assert "askConfirm(" in body
    assert "«Входящие»" in body and "колода папки останется" in body
    assert body.index("setGuard(guard, true)") < body.index("request(")


def test_folder_errors():
    body = _function("folderErrorText")
    assert 'isConflict(error, "duplicate_name")' in body and "уже есть" in body
    assert 'isConflict(error, "inbox")' in body
    assert "error.status === 422) return FOLDER_NAME_TEXT" in body
    assert _const("FOLDER_NAME_MAX") == "64"


# --- texts in a folder --------------------------------------------------------


def test_text_menu():
    body = _function("textItem")
    for label in ('"✍️ Переименовать"', '"📂 Перенести в папку"', '"🗑 Удалить"'):
        assert label in body, label
    assert 'if (text.kind === "text") {' in body and '"✍️ Править текст"' in body
    # A book unfolds into its chapters, a text opens its first one.
    assert 'if (text.kind === "book") {' in body
    assert "chapters.hidden = !chapters.hidden" in body
    assert "showChapter(first.id, back)" in body
    assert "showTextEdit(text.id, back)" in body


def test_text_delete_keeps_the_cards():
    body = _function("deleteText")
    assert "askConfirm(" in body and "Карточки из него останутся" in body
    assert body.index("setGuard(guard, true)") < body.index("request(")


def test_move_lists_the_folders():
    body = _function("pickTargetFolder")
    assert 'api("api/folders")' in body
    assert "folder.id === text.folder_id" in body and "(сейчас здесь)" in body


def test_text_errors():
    body = _function("textsErrorText")
    assert "error.status === 413" in body
    assert 'error.reason === "empty"' in body and 'error.reason === "too_long"' in body
    assert 'isConflict(error, "not_text")' in body
    assert 'isConflict(error, "translating")' in body
    assert "100 000" in _const("TEXT_TOO_LONG_TEXT")
    assert _const("TEXT_MAX_CHARS") == "100000"
    assert _const("TEXT_TITLE_MAX") == "128"


# --- the new text and the edit screen -----------------------------------------


def test_new_text_opens_it_and_names_a_duplicate():
    body = _function("showNewText")
    assert "data.duplicate ? TEXT_DUPLICATE_TEXT" in body
    assert "showChapter(first.id, folderBack(text.folder_id)" in body
    assert _const("TEXT_DUPLICATE_TEXT") == '"Этот текст уже сохранён."'
    assert "textInputError(area.value)" in body
    # The inbox when the list has none to name: folder_id null.
    assert "inbox ? inbox.id : null" in _function("showTexts")


def test_edit_screen():
    body = _function("showTextEdit")
    assert 'data.paragraphs.join("\\n\\n")' in body
    assert 'el("textarea"' in body
    assert '"Сохранить"' in body and '"Отмена"' in body
    # Saved: back to the text.
    assert "showChapter(first.id, folderBack(text.folder_id))" in body
    split = _function("textareaParagraphs")
    assert 'value.split("\\n")' in split and "filter(Boolean)" in split


def test_unsaved_text_is_not_lost_by_back():
    leave = _function("leaveEditor")
    assert "if (dirty()) askConfirm(LEAVE_UNSAVED_TEXT, back);" in leave
    for name in ("showNewText", "showTextEdit"):
        body = _function(name)
        assert "navigate(() => leaveEditor(dirty, back))" in body, name
        assert "leaveEditor(dirty, back)" in body.split('cancel.addEventListener("click"', 1)[1]


def test_answers_for_a_gone_screen_are_dropped():
    for name in (
        "showTexts",
        "showFolder",
        "showNewText",
        "showTextEdit",
        "openTextById",
        "moveText",
        "deleteText",
        "deleteFolder",
        "pickTargetFolder",
    ):
        body = _function(name)
        assert "view === navigation" in body or "view !== navigation" in body, name


# --- the chapter of a text ----------------------------------------------------


def test_chapter_of_a_text():
    body = _function("showChapter")
    assert "if (!back) setPageBack(folderBack(book.folder_id));" in body
    assert "chapterLang = book.source_lang || null;" in body
    assert 'book.kind === "text"' in body and '"✍️ Править текст"' in body
    # No "машинный перевод" banner over a Finnish text.
    assert 'if (book.source_lang !== "fi")' in body
    assert "notice" in body


def test_popup_says_sentence_translation_in_a_finnish_text():
    line = _function("sentenceLine")
    assert 'chapterLang === "fi" ? "перевод предложения: " : "в оригинале: "' in line
    for name in ("renderLookup", "renderPhrase"):
        body = _function(name)
        assert "sentenceLine(data.sentence_ru)" in body, name
        assert '"в оригинале: "' not in body, name
    # 📋 still copies the Finnish sentence from the text itself.
    assert "sentenceCopy(sentenceText(p, address.token), copyStatus)" in _function("renderLookup")


def test_styles_exist():
    for selector in (".texts", ".text-row", "textarea.text-input", ".book-chapters", ".notice"):
        assert selector in STYLE_CSS, selector
