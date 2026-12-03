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
    assert _const("PHRASE_MAX_WORDS") == "4"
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
    assert '"устойчивое выражение" : "свободное сочетание"' in body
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
        assert data.keys() == {
            "phrase_fi",
            "surface",
            "translation_ru",
            "is_idiom",
            "sentence_ru",
            "unknown_words",
            "in_deck",
        }
        assert data["phrase_fi"] == "pitää huolta jostakin" and data["is_idiom"]
        assert data["surface"] == "piti huolta" and not data["in_deck"]

        unknown = await (
            await client.post("/api/phrase", json=_address(3, 3, 4), headers=AUTH)
        ).json()
        assert unknown["unknown_words"] == ["Äänekoski"] and not unknown["is_idiom"]

        # One word, five words, across a sentence, backwards, past the paragraph.
        for bad in (
            _address(2, 1, 1),
            _address(0, 0, 4),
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
