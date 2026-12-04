"""Static checks on the reader's phrases (plan 2026-11-20-kirjakaveri-reader,
"П9"): the long press and drag (user-select and touch-callout off on the
words, a {passive: false} touchmove that only prevents while selecting,
vertical swipes off during the drag, contextmenu cancelled, the mouse by
pointer events), the "⟷ Выражение" fallback, ?debug=touch, the phrase popup
and its /api/phrase* calls, the phrase's flashcard. And the stub server
(tests/decks_stub.py) answers /api/phrase* in the contract's shapes."""

import re

import pytest
from aiohttp.test_utils import TestClient, TestServer
from decks_stub import CHAPTER_DECK, CHAPTER_ID, CHAPTER_TEXT, make_decks_stub_app
from learn_stub import CARDS, FAKE_TELEGRAM_JS
from test_reader_static import APP_JS, _calls, _routes, phrase_merged
from test_reader_static_learn import STYLE_CSS, _const, _function

from kielikaveri.translate.fst_check import split_words

PHRASE_CALLS = {
    "/api/phrase": {"POST"},
    "/api/phrase/cards": {"POST"},
    "/api/phrase/tts": {"POST"},
}
AUTH = {"Authorization": "tma stub"}
# /api/phrase v2 (П10).
V2_KEYS = {
    "phrase_fi",
    "surface",
    "translation_ru",
    "is_idiom",
    "sentence_ru",
    "unknown_words",
    "in_deck",
    "words",
    "note_ru",
    "suggestion",
}


# --- calls and routes ---------------------------------------------------------


def test_phrase_calls_and_methods():
    calls = _calls()
    for path, methods in PHRASE_CALLS.items():
        assert calls.get(path) == methods, path


def test_phrase_calls_are_routes_once_the_server_is_merged():
    routes = _routes()
    if not phrase_merged(routes):
        pytest.skip("server routes (reader-phrase-api) not merged yet")
    for path, methods in PHRASE_CALLS.items():
        assert path in routes, path
        assert methods <= routes[path], (path, routes[path])


def test_phrase_address_follows_the_contract():
    body = _function("openPhrase")
    assert (
        "const address = { chapter_id: chapterId, paragraph: Number(p.dataset.p), start, end };"
        in body
    )
    assert 'api("api/phrase", { body: address, signal: mine.controller.signal })' in body
    render = _function("renderPhrase")
    assert 'request("api/phrase/tts", { body: address, signal })' in render
    assert 'api("api/phrase/cards", { body: address })' in render


# --- the gesture --------------------------------------------------------------


def test_words_are_not_selectable_and_have_no_callout():
    rule = re.search(r"\.text, \.text \.w \{([^}]*)\}", STYLE_CSS)
    assert rule, "no rule on the words"
    for decl in ("user-select: none", "-webkit-user-select: none", "-webkit-touch-callout: none"):
        assert decl in rule.group(1), decl
    assert ".text .w.sel" in STYLE_CSS


def test_long_press_and_drag():
    assert _const("LONG_PRESS_MS") == "350"
    assert _const("MOVE_SLOP_PX") == "10"
    assert _const("PHRASE_MAX_WORDS") == "5"
    body = _function("phraseGesture")
    assert "setTimeout(() => select(span), LONG_PRESS_MS)" in body
    assert "> MOVE_SLOP_PX) cancelPress()" in body
    assert "document.elementFromPoint(x, y)" in body
    assert "haptic()" in body and "tg.HapticFeedback.selectionChanged()" in _function("haptic")
    # Vertical swipes off while dragging, on again at the end.
    assert "verticalSwipes(false)" in body and "verticalSwipes(true)" in body
    swipes = _function("verticalSwipes")
    assert "tg.enableVerticalSwipes" in swipes and "tg.disableVerticalSwipes" in swipes
    assert 'text.addEventListener("contextmenu", (event) => event.preventDefault());' in body
    # The mouse: pointer events, touch left to the touch events.
    assert 'text.addEventListener("pointerdown"' in body
    assert 'event.pointerType === "touch" || event.button !== 0' in body


def test_touchmove_prevents_only_while_selecting():
    body = _function("phraseGesture")
    move = body.split('text.addEventListener("touchmove"', 1)[1].split("{ passive: false });", 1)
    assert len(move) == 2, "touchmove is not {passive: false}"
    handler = move[0]
    assert "if (selection) event.preventDefault();" in handler
    assert handler.count("preventDefault") == 1
    # touchstart stays passive: the chapter scrolls as before.
    assert re.search(r'addEventListener\("touchstart"[\s\S]*?\{ passive: true \}\);', body)
    assert APP_JS.count("{ passive: false }") == 1


def test_range_is_capped_by_words_and_sentence():
    body = _function("phraseRange")
    assert "anchor + PHRASE_MAX_WORDS - 1" in body and "anchor - PHRASE_MAX_WORDS + 1" in body
    assert "sentences[end] !== sentences[anchor]" in body
    assert "sentences[start] !== sentences[anchor]" in body
    # The sentences come from the chapter payload's pieces.
    assert "chapter.paragraphs.map(sentenceIds)" in _function("textBlock")
    assert "SENTENCE_END_RE.exec(gap)" in _function("endsSentence")


def test_a_released_press_is_not_a_tap():
    text = _function("textBlock")
    assert "if (gesture.swallowsClick()) {" in text
    finish = _function("phraseGesture").split("const finish", 1)[1].split("\n  };", 1)[0]
    assert "verticalSwipes(true)" in finish
    assert "onPhrase(done.p, done.start, done.end)" in finish
    # One word held and released: the word's popup.
    assert "onWord(done.words[done.anchor])" in finish


# --- the fallback: two taps ---------------------------------------------------


def test_two_taps_fallback():
    render = _function("renderLookup")
    assert '"⟷ Выражение"' in render and "startPhrasePick(address)" in render
    assert _const("PHRASE_PICK_TEXT") == '"Тапни последнее слово выражения."'
    assert "PHRASE_PICK_TEXT" in _function("startPhrasePick")
    assert "if (phrasePick) pickPhraseEnd(chapter.id, sentences, word);" in _function("textBlock")
    pick = _function("pickPhraseEnd")
    assert "phraseRange(" in pick and "openPhrase(chapterId, p, start, end)" in pick
    # Closing the popup ends the pick.
    assert "phrasePick = null;" in _function("closePopup")


# --- ?debug=touch -------------------------------------------------------------


def test_debug_touch_overlay():
    assert 'if (params.get("debug") === "touch") startTouchDebug();' in APP_JS
    assert _const("DEBUG_LINES") == "20"
    events = _const("DEBUG_EVENTS")
    for event in ("touchstart", "touchmove", "touchend", "pointerdown", "pointermove", "pointerup"):
        assert f'"{event}"' in events, event
    body = _function("startTouchDebug")
    assert "event.defaultPrevented" in body and "clientX" in body and "event.type" in body
    assert "describeTarget(event.target)" in body
    assert "{ passive: true }" in body
    # Styled by its class, no style attribute strings.
    assert 'class: "debug-touch"' in body and ".debug-touch" in STYLE_CSS
    assert "pointer-events: none" in STYLE_CSS.split(".debug-touch", 1)[1].split("}", 1)[0]
    assert 'setAttribute("style"' not in APP_JS and ".style.cssText" not in APP_JS


# --- the popup ----------------------------------------------------------------


def test_phrase_popup_shows_the_contract_fields():
    body = _function("renderPhrase")
    for field in (
        "data.phrase_fi",
        "data.surface",
        "data.translation_ru",
        "data.is_idiom",
        "data.sentence_ru",
        "data.unknown_words",
        "data.in_deck",
    ):
        assert field in body, field
    assert "phraseKindText(data.is_idiom)" in body
    assert '"устойчивое выражение" : "как в тексте"' in _function("phraseKindText")
    assert "⚠️" in body and '"🔊"' in body and '"➕"' in body
    assert 'markAdded(add, "duplicate")' in body
    errors = _function("phraseErrorText")
    assert (
        'error.status === 400 && error.reason === "bad_range") return PHRASE_RANGE_TEXT' in errors
    )
    assert 'error.reason === "no_openai"' in errors
    assert "addCard(() =>" in body


def test_phrase_popup_is_aborted_like_a_lookup():
    body = _function("openPhrase")
    assert "closePopup();" in body and "new AbortController()" in body
    assert 'error.name === "AbortError"' in body
    assert "for (const span of current.spans)" in _function("closePopup")


# --- the flashcard and the word screen ----------------------------------------


def test_pattern_flashcard():
    text = _function("cardText")
    assert 'card.kind === "pattern"' in text
    pattern = text.split('card.kind === "pattern"', 1)[1].split('if (card.type === "inflection")')[
        0
    ]
    assert "front: card.lemma" in pattern and "phraseExample(card)" in pattern
    assert "front: card.translation_ru" in pattern and "card.example_ru" in pattern
    assert "text.context ? text.context() : null" in _function("showCard")
    example = _function("phraseExample")
    assert "card.phrase_span" in example and "Array.from(card.example_fi)" in example
    assert 'el("mark", { class: "phrase" }' in example
    assert "mark.phrase" in STYLE_CSS


def test_pattern_word_screen_has_no_forms():
    assert 'note.kind !== "pattern" && note.forms_verified' in _function("renderNote")


def test_fake_telegram_has_the_drag_calls():
    for name in ("HapticFeedback", "disableVerticalSwipes()", "enableVerticalSwipes()"):
        assert name in FAKE_TELEGRAM_JS, name


def test_learn_stub_has_pattern_cards():
    patterns = [card for card in CARDS if card.get("kind") == "pattern"]
    assert {card["type"] for card in patterns} == {"recognition", "production"}
    for card in patterns:
        start, end = card["phrase_span"]
        assert 0 <= start < end <= len(card["example_fi"])


# --- the stub server ----------------------------------------------------------


def _stub():
    return TestClient(TestServer(make_decks_stub_app(llm_delay=0, delete_delay=0, delay=0)))


def _address(paragraph, start, end):
    return {"chapter_id": CHAPTER_ID, "paragraph": paragraph, "start": start, "end": end}


async def test_stub_phrase_contract():
    async with _stub() as client:
        books = await (await client.get("/api/books", headers=AUTH)).json()
        assert books["books"][0]["chapters"][0]["id"] == CHAPTER_ID
        chapter = await (await client.get(f"/api/chapters/{CHAPTER_ID}", headers=AUTH)).json()
        assert chapter["paragraphs"] == [split_words(text) for text, _ in CHAPTER_TEXT]

        response = await client.post("/api/phrase", json=_address(2, 1, 2), headers=AUTH)
        assert response.status == 200
        data = await response.json()
        assert data.keys() == V2_KEYS
        assert data["phrase_fi"] == "pitää huolta jostakin" and data["is_idiom"]
        assert data["surface"] == "piti huolta" and not data["in_deck"]

        unknown = await (
            await client.post("/api/phrase", json=_address(3, 3, 4), headers=AUTH)
        ).json()
        assert unknown["unknown_words"] == ["Äänekoski"] and not unknown["is_idiom"]

        # One word, six words, across a sentence, backwards, past the paragraph.
        for bad in (
            _address(2, 1, 1),
            _address(4, 0, 5),
            _address(2, 5, 6),
            _address(2, 2, 1),
            _address(0, 3, 5),
        ):
            response = await client.post("/api/phrase", json=bad, headers=AUTH)
            assert (response.status, await response.json()) == (400, {"reason": "bad_range"})
        response = await client.post("/api/phrase", json=_address(9, 0, 1), headers=AUTH)
        assert response.status == 422
        response = await client.post(
            "/api/phrase", json={**_address(2, 1, 2), "start": "1"}, headers=AUTH
        )
        assert response.status == 400

        statuses = []
        for _ in range(2):
            response = await client.post("/api/phrase/cards", json=_address(2, 1, 2), headers=AUTH)
            statuses.append((await response.json())["status"])
        assert statuses == ["saved", "duplicate"]
        again = await (
            await client.post("/api/phrase", json=_address(2, 1, 2), headers=AUTH)
        ).json()
        assert again["in_deck"]
        notes = await (
            await client.get(f"/api/decks/{CHAPTER_DECK}/notes?limit=100", headers=AUTH)
        ).json()
        saved = [note for note in notes["notes"] if note["lemma"] == "pitää huolta jostakin"]
        assert len(saved) == 1 and saved[0]["pos"] is None
        detail = await (await client.get(f"/api/notes/{saved[0]['id']}", headers=AUTH)).json()
        assert not detail["forms"] and {card["type"] for card in detail["cards"]} == {
            "recognition",
            "production",
        }

        tts = await client.post("/api/phrase/tts", json=_address(2, 1, 2), headers=AUTH)
        assert tts.status == 200 and tts.content_type == "audio/wav"

        await client.get("/stub/llm/no_openai")
        response = await client.post("/api/phrase", json=_address(2, 1, 2), headers=AUTH)
        assert (response.status, await response.json()) == (503, {"reason": "no_openai"})


# --- review fixes -------------------------------------------------------------


def test_phrase_button_click_does_not_close_the_popup():
    # "⟷ Выражение" replaces the popup's content: the clicked button is
    # detached, so the document's handler must not see it as outside.
    render = _function("renderLookup")
    button = render.split('phrase.addEventListener("click"', 1)[1].split("});", 1)[0]
    assert "event.stopPropagation();" in button and "startPhrasePick(address)" in button
    outside = APP_JS.split('document.addEventListener("click"', 1)[1].split("});", 1)[0]
    assert "!event.target.isConnected" in outside
    assert outside.index("isConnected") < outside.index("closePopup()")


def test_released_drag_click_does_not_close_the_popup():
    # A mouse let go on another word clicks their common <p>; let go outside
    # the text, something further up: neither is a tap outside the popup.
    text = _function("textBlock")
    assert "if (gesture.swallowsClick()) {\n      event.stopPropagation();" in text
    outside = APP_JS.split('document.addEventListener("click"', 1)[1].split("});", 1)[0]
    assert "Date.now() < gestureClickUntil" in outside
    assert "gestureClickUntil = Date.now() + 400;" in _function("phraseGesture")


def test_pattern_back_does_not_repeat_the_context():
    text = _function("cardText")
    assert 'contextField: "example_ru"' in text and 'contextField: "example_fi"' in text


def test_word_screen_knows_the_kind():
    assert 'note.kind !== "pattern"' in _function("renderNote")


# --- П10: free combinations, the breakdown, 💡 --------------------------------


def test_suggestion_goes_the_drag_way():
    # 💡 marks the range and asks /api/phrase through openPhrase, the function
    # a released drag (and the two-tap fallback) calls: no fetch of its own.
    render = _function("renderPhrase")
    assert "💡 Лучше учить: ${suggestion.surface}" in render
    assert "suggestion.phraseRu ? ` — ${suggestion.phraseRu}`" in render
    better = render.split('better.addEventListener("click"', 1)[1].split("});", 1)[0]
    assert "openPhrase(address.chapter_id, p, suggestion.start, suggestion.end);" in better
    assert "api(" not in better and "request(" not in better
    assert "(p, start, end) => openPhrase(chapter.id, p, start, end)" in _function("textBlock")
    assert "openPhrase(chapterId, p, start, end)" in _function("pickPhraseEnd")
    assert APP_JS.count('api("api/phrase",') == 1
    opened = _function("openPhrase")
    assert 'span.classList.add("active")' in opened and "keepVisible(mine.span)" in opened
    # Kept only when it can be marked: 2..PHRASE_MAX_WORDS words of the paragraph.
    pick = _function("phraseSuggestion")
    assert "end - start + 1 > PHRASE_MAX_WORDS" in pick and "end <= start" in pick
    assert "end >= words.length" in pick and "Number.isInteger(start)" in pick


def test_phrase_popup_breakdown_and_note():
    render = _function("renderPhrase")
    assert "phraseWords(data.words)" in render and "breakdownDetails(words)" in render
    assert "noteLine(data.note_ru)" in render
    # phrase_fi and the translation on top, then the label, the breakdown,
    # the note, 💡 and the original sentence.
    order = [
        "data.phrase_fi",
        "data.translation_ru",
        "phraseKindText(data.is_idiom)",
        "breakdownDetails(words)",
        "noteLine(data.note_ru)",
        "💡",
        "data.sentence_ru",
    ]
    positions = [render.index(marker) for marker in order]
    assert positions == sorted(positions)
    details = _function("breakdownDetails")
    assert 'el("summary", {}, "Разбор")' in details
    assert "words.length <= BREAKDOWN_OPEN_MAX" in details and "details.open = true" in details
    row = _function("breakdownRow")
    assert "if (word.lemma)" in row and "«${word.translation_ru}»" in row
    assert "`, ${word.form_ru}`" in row
    # Missing or odd fields are no breakdown: old cards must not break.
    words = _function("phraseWords")
    assert "if (!Array.isArray(words)) return [];" in words
    assert ".breakdown" in STYLE_CSS


def test_learn_back_has_the_breakdown():
    body = _function("showCard")
    block = body.split('if (card.kind === "pattern") {', 1)[1].split("\n  }\n", 1)[0]
    assert "phraseWords(card.words)" in block and "breakdownList(words)" in block
    assert "noteLine(card.note_ru)" in block
    # Under the answer, before the sentences.
    assert body.index("breakdownList(words)") < body.index("phraseExample(card) :")
    assert body.index('class: "answer"') < body.index("breakdownList(words)")


def test_word_screen_breakdown_instead_of_forms():
    body = _function("renderNote")
    assert 'note.kind === "pattern" ? phraseWords(note.words) : []' in body
    assert 'el("h2", {}, "Разбор"), breakdownList(words)' in body
    assert "noteLine(note.note_ru)" in body
    assert 'typeof note.is_idiom === "boolean"' in body
    assert "phraseKindText(note.is_idiom)" in body
    assert 'note.kind !== "pattern" && note.forms_verified' in body


# --- П10 10.7: a tap outside an open field is "Отмена" ------------------------


def _capture_listener(event: str) -> str:
    """The body of the capture-phase document listener for `event`."""
    head = f'document.addEventListener("{event}", (event) => {{'
    for chunk in APP_JS.split(head)[1:]:
        body = chunk.split("\n}", 1)[0]
        if chunk[len(body) :].startswith("\n}, true);"):
            return body
    raise AssertionError(f"no capture listener for {event}")


def test_outside_tap_cancels_the_open_field():
    # On the click, not on the press: a finger that scrolls sends no click,
    # so a scroll keeps the field (review of П10).
    click = _capture_listener("click")
    assert "openEdit.editor.node.contains(event.target)" in click
    assert "if (!cancelOpenEdit()) return;" in click
    # The tapped button's own action does not run.
    assert "event.preventDefault();" in click and "event.stopImmediatePropagation();" in click
    assert 'document.addEventListener("pointerdown"' not in APP_JS
    assert "cancelOpenEdit" not in APP_JS.split("function phraseGesture", 1)[1].split("\n}\n", 1)[0]
    cancel = _function("cancelOpenEdit")
    # Gone from the page: nothing to cancel; sent ("…"): not cancelled.
    assert "!edit.editor.node.isConnected" in cancel
    assert "if (edit.editor.guard.busy) return false;" in cancel
    assert "edit.cancel();" in cancel
    editor = _function("inlineEditor")
    assert "openEdit = { editor, cancel: cancelEdit };" in editor
    assert 'cancel.addEventListener("click", cancelEdit);' in editor
    assert "openEdit = null;" in _function("navigate")


def test_card_does_not_flip_on_copy_text_or_a_selection():
    body = _function("showCard")
    click = body.split('ui.node.addEventListener("click"', 1)[1].split("});", 1)[0]
    assert 'event.target.closest(".copy-manual") || hasSelectionIn(ui.node)' in click
    assert click.index("hasSelectionIn") < click.index("flip(ui)")
    selection = _function("hasSelectionIn")
    assert "selection.isCollapsed" in selection and "node.contains(" in selection


def test_back_button_cancels_the_open_field_first():
    body = _function("setBack")
    assert "if (!cancelOpenEdit()) handler();" in body
    assert "tg.BackButton.onClick(setBack.current);" in body


# --- П10 10.8: copying --------------------------------------------------------


def test_popups_are_selectable_the_text_is_not():
    rule = re.search(r"\n\.popup \{\s*(user-select[^}]*)\}", STYLE_CSS)
    assert rule, "no user-select rule on the popup"
    assert "user-select: text" in rule.group(1) and "-webkit-user-select: text" in rule.group(1)
    words = re.search(r"\.text, \.text \.w \{([^}]*)\}", STYLE_CSS).group(1)
    assert "user-select: none" in words
    # The long press and the contextmenu are the chapter text's only.
    assert APP_JS.count('"contextmenu"') == 2  # the text's listener and the debug list
    assert 'text.addEventListener("contextmenu"' in _function("phraseGesture")
    assert APP_JS.count('addEventListener("touchstart"') == 1


def test_copy_buttons_and_fallbacks():
    copy = _function("copyText")
    assert "clipboard.writeText(text)" in copy and "pending.then(copied, fallback)" in copy
    assert "legacyCopy(text)" in copy and "copyByHand(text, status)" in copy
    assert _const("COPIED_TEXT") == '"Скопировано"'
    assert _const("COPY_BY_HAND_TEXT") == '"Скопируй вручную: "'
    legacy = _function("legacyCopy")
    assert 'el("textarea", { class: "copy-buffer", readonly: ""' in legacy
    assert 'document.execCommand("copy")' in legacy and "area.remove();" in legacy
    assert "selectAllChildren(node)" in _function("copyByHand")
    assert ".copy-buffer" in STYLE_CSS and ".copy-manual" in STYLE_CSS
    # The word and the phrase as in the text, next to 🔊; the sentence too.
    lookup = _function("renderLookup")
    assert "const surface = current.span.textContent;" in lookup
    assert 'el("div", { class: "actions" }, speak, copy, add, phrase)' in lookup
    assert "sentenceCopy(sentenceText(p, address.token), copyStatus)" in lookup
    phrase = _function("renderPhrase")
    assert 'el("div", { class: "actions" }, speak, copy, add)' in phrase
    assert "copyButton(() => surface, copyStatus" in phrase
    assert "sentenceCopy(sentenceText(p, address.start), copyStatus)" in phrase
    assert "sentenceIds(pieces)" in _function("sentenceText")
    # The word screen's lemma and example, a card's back.
    note = _function("renderNote")
    assert "copyButton(() => note.lemma, copyStatus" in note
    assert "copyButton(() => note.example_fi, copyStatus" in note
    card = _function("showCard")
    assert "copyButton(() => card.lemma, copyStatus" in card
    assert "copyButton(() => card.example_fi, copyStatus" in card


# --- П10: the stub's /api/phrase v2 -------------------------------------------


async def test_stub_phrase_v2():
    async with _stub() as client:

        async def ask(paragraph, start, end):
            response = await client.post(
                "/api/phrase", json=_address(paragraph, start, end), headers=AUTH
            )
            assert response.status == 200, (paragraph, start, end)
            data = await response.json()
            assert data.keys() == V2_KEYS
            return data

        free = await ask(4, 7, 8)
        assert free["phrase_fi"] == free["surface"] == "vilahtelevista kuvista"
        assert not free["is_idiom"] and free["translation_ru"] == "от мелькающих картинок"
        assert free["words"] == [
            {
                "surface": "vilahtelevista",
                "lemma": "vilahdella",
                "form_ru": "причастие наст. вр. от vilahdella, мн. ч., элатив",
                "translation_ru": "мелькать",
            },
            {
                "surface": "kuvista",
                "lemma": "kuva",
                "form_ru": "мн. ч., элатив",
                "translation_ru": "картинка",
            },
        ]
        assert free["note_ru"] == "-sta здесь от kiihottua jostakin «возбуждаться от чего-то»"
        assert free["suggestion"] == {
            "start": 5,
            "end": 8,
            "surface": "hänen päässään vilahtelevista kuvista",
            "phrase_ru": "мелькающие у него в голове картинки",
        }
        # The suggestion's range is a valid address: 💡 opens it.
        better = await ask(4, 5, 8)
        assert better["surface"] == "hänen päässään vilahtelevista kuvista"
        assert better["suggestion"] is None
        # Five words, the comma kept as in the text.
        five = await ask(4, 4, 8)
        assert five["surface"] == "kyselyistään, hänen päässään vilahtelevista kuvista"
        assert len(five["words"]) == 5
        # A free combination opening the sentence: its first letter lowered.
        assert (await ask(4, 0, 1))["phrase_fi"] == "minä tunsin"

        idiom = await ask(2, 1, 2)
        assert idiom["is_idiom"] and idiom["phrase_fi"] == "pitää huolta jostakin"
        assert [word["lemma"] for word in idiom["words"]] == ["pitää", "huoli"]
        start, end = idiom["suggestion"]["start"], idiom["suggestion"]["end"]
        assert idiom["suggestion"]["surface"] == "piti huolta äidistään"
        assert (await ask(2, start, end))["phrase_fi"] == "pitää huolta äidistä"
        pida = await ask(3, 0, 1)
        assert (await ask(3, pida["suggestion"]["start"], pida["suggestion"]["end"]))["is_idiom"]

        # An unknown word: lemma "" in the breakdown.
        unknown = await ask(3, 3, 4)
        assert unknown["words"][0] == {
            "surface": "Äänekoski",
            "lemma": "",
            "form_ru": "",
            "translation_ru": "",
        }

        # ➕ keeps the breakdown on the note.
        await client.post("/api/phrase/cards", json=_address(4, 7, 8), headers=AUTH)
        notes = await (
            await client.get(f"/api/decks/{CHAPTER_DECK}/notes?limit=100", headers=AUTH)
        ).json()
        saved = next(note for note in notes["notes"] if note["lemma"] == "vilahtelevista kuvista")
        detail = await (await client.get(f"/api/notes/{saved['id']}", headers=AUTH)).json()
        assert detail["words"] == free["words"] and detail["note_ru"] == free["note_ru"]
        assert detail["is_idiom"] is False


def test_learn_stub_has_a_phrase_with_its_breakdown():
    free = next(card for card in CARDS if card["id"] == "c-phrase-free")
    assert free["kind"] == "pattern" and free["is_idiom"] is False
    assert [word["lemma"] for word in free["words"]] == ["vilahdella", "kuva"]
    assert free["note_ru"]
    start, end = free["phrase_span"]
    assert free["example_fi"][start:end] == "vilahtelevista kuvista"
