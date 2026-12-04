"""A stand-in server for checking the decks screens (plan
2026-11-20-kirjakaveri-reader, "П6", stage К2) by hand, without the bot, the
database or Telegram: the real static files, under the real CSP, plus fake
/api/decks* and /api/notes* answers in the contract's shapes, kept in memory.
The learning tab is tests/learn_stub.py's (its fake Telegram too), the books
tab is empty, and chapter "ch-1" opens for "📖 Открыть главу".

    uv run python tests/decks_stub.py [--port 8099] [--llm-delay 1.5]
                                      [--llm-mode ok] [--delete-delay 0.4]

then open http://localhost:8099/?screen=decks (or ?screen=search, or
?screen=search&q=talo; a phone-sized window in the browser's dev tools shows
the phone layout).
The fake Telegram's BackButton is a floating "← Back" button and
tg.showConfirm is the browser's confirm. Every API call is printed.

What to try:
- "Общая": search "ä"/"Ä" (äiti, pää, hyvä), "дом", "ДОМ", "mennää" (puhekieli);
  the search on the list screen finds "kissa" too, a word in no deck.
- "Большая колода": 130 words, loaded 50 at a time while scrolling.
- "Покаянные дни - гл.1": a chapter deck, "📖 Открыть главу"; its "talo"
  moved to "Общая" answers 409 duplicate_in_target.
- "Старая книга - гл.3": a chapter deck whose book is gone (chapter null).
- A word's screen: ✍️ (or a tap on the text) right of the lemma and of the
  translation opens the field in place; Enter saves, Esc cancels. "talo" in
  "Общая" shows the forms by form_label ("genetiivi - kenen? ..."), "äiti"
  by their keys (no form_label), the rest collapsed: "ещё не открыто: 3 формы".
- The lemma's edit waits --llm-delay seconds ("…" on the button); renaming a
  word to one already in the deck (talo -> äiti in "Общая") answers 409
  duplicate. GET /stub/llm/<mode> switches it to answer no_openai (503), rate
  or daily (503), openai (502), or ok again.
- 🗑 Удалить waits --delete-delay seconds; a second delete of the same word
  answers 404 (GET /stub/undelete brings the seed back).
- Delete every deck: the next list makes "Общая" again, like the bot.

Phrases (П9, П10), in "📖 Книги" -> "Глава 1" (or "📖 Открыть главу"):
- hold a word 350 ms (the mouse button, or a finger in the dev tools' touch
  mode), then drag over the next words: at most 5, never past the sentence;
  release -> the phrase popup. "piti huolta" and "Pidä kiinni" are idioms
  (dictionary form, "устойчивое выражение"), "Äänekoski oli" carries ⚠️
  (unknown_words), the rest free combinations "как в тексте".
- П10: every popup has "Разбор" (a row per word), 📋 next to 🔊 and
  "📋 предложение целиком". The last paragraph's "vilahtelevista kuvista"
  shows note_ru and "💡 Лучше учить: hänen päässään vilahtelevista kuvista";
  a tap on 💡 marks those 4 words as a drag does and asks /api/phrase for
  them. "piti huolta" and "Pidä kiinni" have a 💡 too. "kyselyistään, ...
  kuvista" is 5 words (folded "Разбор").
  ➕ saves a pattern note in "Покаянные дни - гл.1"; the second ➕ (or the
  popup again) says "✓ уже в колоде".
- the fallback: tap a word, "⟷ Выражение", tap the phrase's last word.
- /api/phrase waits --llm-delay seconds and follows GET /stub/llm/<mode>
  like the lemma edit; a range of 1 or 6 words or across sentences is 400.
- П10 10.7: open ✍️ on a word screen (or rename a deck), then tap 🔊,
  "📂 Перенести", "🗑 Удалить" or the "← Back" button: the field closes, the
  old text is back, nothing else happens. With the lemma's "…" (waiting
  --llm-delay) a tap outside does not cancel the edit.
- П10 10.8: 📋 by the lemma and the example on a word screen, on a card's
  back; text in the popups can be selected. "vilahtelevista kuvista" in
  "Общая" shows "Разбор" and the note instead of forms.
- ?debug=touch on any screen: the last 20 touch/pointer events on top.
- The learning tab has phrase cards (🇫🇮 and 🇷🇺) with the phrase marked;
  their backs show "Разбор" and the note (П10).

Also used by tests/test_reader_static_decks.py, which keeps it in step with
the contract.
"""

import argparse
import asyncio
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import count

from aiohttp import web
from learn_stub import BOOKS, _beep_wav, make_stub_app

from kielikaveri.grammar import FORM_TASKS
from kielikaveri.reader.sentences import sentence_of_word, split_sentences
from kielikaveri.translate.fst_check import split_words

DECK_NAME_MAX = 64
SEARCH_MAX = 50
PAGE_DEFAULT = 50
PAGE_MAX = 100
LLM_MODES = {
    "ok": None,
    "no_openai": (503, "no_openai"),
    "rate": (503, "rate"),
    "daily": (503, "daily"),
    "openai": (502, "openai"),
}
GENERAL = "Общая"
CHAPTER_DECK = "d-chapter"
CHAPTER_ID = "ch-1"
CHAPTER_NAME = "Покаянные дни - гл.1"
BOOK_TITLE = "Покаянные дни"

# The chapter behind "📖 Открыть главу" and the books tab: made-up
# sentences, cut into words by the real split_words, with the Russian side
# of each sentence for "в оригинале".
CHAPTER_TEXT = [
    ("Hän lähti talosta aikaisin aamulla.", ["Он ушёл из дома рано утром."]),
    ("Talon ovi oli auki.", ["Дверь дома была открыта."]),
    (
        "Hän piti huolta äidistään koko talven. Sitten hän lähti kotoa.",
        ["Всю зиму он заботился о матери.", "Потом он ушёл из дома."],
    ),
    (
        "– Pidä kiinni kaiteesta! Äänekoski oli kaukana.",
        ["– Держись за перила!", "До Ээнекоски было далеко."],
    ),
    # П10's example (plan, "Что не так"): "vilahtelevista kuvista" is a free
    # combination, "hänen päässään vilahtelevista kuvista" the better pick.
    (
        (
            "Minä tunsin hänen kiihottuneen kyselyistään, hänen päässään vilahtelevista kuvista."
            " Hän ei nukkunut."
        ),
        [
            (
                "Я чувствовал, что он возбуждён от своих расспросов, от мелькающих у него"
                " в голове картинок."
            ),
            "Он не спал.",
        ],
    ),
]
VILAHTELEVISTA_NOTE = "-sta здесь от kiihottua jostakin «возбуждаться от чего-то»"
# П9/П10: what the model would make of a few ranges (the words lowercased).
# A set phrase (is_idiom) has its dictionary form; anything else is a free
# combination, as it stands in the text. suggestion: (start, end, phrase_ru)
# in the paragraph's word numbers, the 💡 better pick.
PHRASES = {
    ("piti", "huolta"): {
        "phrase_fi": "pitää huolta jostakin",
        "translation_ru": "заботиться о ком-то",
        "is_idiom": True,
        "note_ru": "",
        "suggestion": (1, 3, "заботиться о матери"),
    },
    ("piti", "huolta", "äidistään"): {
        "phrase_fi": "pitää huolta äidistä",
        "translation_ru": "заботиться о матери",
        "is_idiom": True,
        "note_ru": "huolta pitää управляет элативом: äidistään «о своей матери».",
    },
    ("pidä", "kiinni"): {
        "phrase_fi": "pitää kiinni jostakin",
        "translation_ru": "держаться за что-то",
        "is_idiom": True,
        "note_ru": "",
        "suggestion": (0, 2, "держись за перила"),
    },
    ("pidä", "kiinni", "kaiteesta"): {
        "phrase_fi": "pitää kiinni kaiteesta",
        "translation_ru": "держаться за перила",
        "is_idiom": True,
        "note_ru": "",
    },
    ("vilahtelevista", "kuvista"): {
        "translation_ru": "от мелькающих картинок",
        "is_idiom": False,
        "note_ru": VILAHTELEVISTA_NOTE,
        "suggestion": (5, 8, "мелькающие у него в голове картинки"),
    },
    ("päässään", "vilahtelevista", "kuvista"): {
        "translation_ru": "от мелькающих в голове картинок",
        "is_idiom": False,
        "note_ru": VILAHTELEVISTA_NOTE,
        "suggestion": (5, 8, "мелькающие у него в голове картинки"),
    },
    ("hänen", "päässään", "vilahtelevista", "kuvista"): {
        "translation_ru": "от мелькающих у него в голове картинок",
        "is_idiom": False,
        "note_ru": VILAHTELEVISTA_NOTE,
    },
    ("kyselyistään", "hänen", "päässään", "vilahtelevista", "kuvista"): {
        "translation_ru": "от своих расспросов, от мелькающих у него в голове картинок",
        "is_idiom": False,
        "note_ru": "Оба элатива (-sta) от kiihottua jostakin «возбуждаться от чего-то».",
    },
}
# П10: the stub's breakdown of a word (lowercased): (lemma, translation,
# form). A word not here gets lemma "" (the client shows its surface alone).
STUB_WORDS = {
    "minä": ("minä", "я", "номинатив"),
    "tunsin": ("tuntea", "чувствовать", "прош. вр., 1 л. ед. ч."),
    "hänen": ("hän", "он, она", "генитив"),
    "kiihottuneen": ("kiihottua", "возбуждаться", "причастие прош. вр., генитив"),
    "kyselyistään": ("kysely", "расспрос", "мн. ч., элатив, притяж. суфф. 3 л."),
    "päässään": ("pää", "голова", "инессив, притяж. суфф. 3 л."),
    "vilahtelevista": (
        "vilahdella",
        "мелькать",
        "причастие наст. вр. от vilahdella, мн. ч., элатив",
    ),
    "kuvista": ("kuva", "картинка", "мн. ч., элатив"),
    "hän": ("hän", "он, она", "номинатив"),
    "piti": ("pitää", "держать", "прош. вр., 3 л. ед. ч."),
    "huolta": ("huoli", "забота", "партитив"),
    "äidistään": ("äiti", "мама", "элатив, притяж. суфф. 3 л."),
    "pidä": ("pitää", "держать", "повелит. накл., 2 л. ед. ч."),
    "kiinni": ("kiinni", "крепко, закрыто", "наречие"),
    "kaiteesta": ("kaide", "перила", "элатив"),
    "lähti": ("lähteä", "уходить", "прош. вр., 3 л. ед. ч."),
    "talosta": ("talo", "дом", "элатив"),
    "aikaisin": ("aikaisin", "рано", "наречие"),
    "aamulla": ("aamu", "утро", "адессив"),
    "talon": ("talo", "дом", "генитив"),
    "ovi": ("ovi", "дверь", "номинатив"),
    "oli": ("olla", "быть", "прош. вр., 3 л. ед. ч."),
    "auki": ("auki", "открыто", "наречие"),
    "kaukana": ("kaukana", "далеко", "наречие"),
}
# Words the stub's "FST" does not know: they come back in unknown_words.
UNKNOWN_WORDS = {"äänekoski"}
PHRASE_MIN_WORDS = 2
PHRASE_MAX_WORDS = 5

NOUN_FORMS = {
    "genetiivi": "{}n",
    "partitiivi": "{}a",
    "inessiivi": "{}ssa",
    "elatiivi": "{}sta",
}


def _iso(delta: timedelta) -> str:
    return (datetime.now(UTC) + delta).isoformat()


def _cards(
    pos: str | None, forms: dict | None, *, reviewed: bool, labels: bool = True
) -> list[dict]:
    """Two word cards (one reviewed a few times when `reviewed`), plus an
    inflection card per form: the first introduced, the rest not yet. With
    `labels` the inflection cards carry form_label (FORM_TASKS[form].label,
    as GET /api/notes/{id} does since П8 8.5.5); without, the old shape."""
    cards = [
        {
            "type": "recognition",
            "form": None,
            "form_label": None,
            "status": "introduced",
            "state": "review" if reviewed else "learning",
            "due": _iso(timedelta(days=7) if reviewed else timedelta(hours=-1)),
            "reps": 5 if reviewed else 0,
            "lapses": 1 if reviewed else 0,
        },
        {
            "type": "production",
            "form": None,
            "form_label": None,
            "status": "introduced",
            "state": "learning",
            "due": _iso(timedelta(hours=-2)),
            "reps": 2 if reviewed else 0,
            "lapses": 0,
        },
    ]
    for i, key in enumerate(forms or {}):
        cards.append(
            {
                "type": "inflection",
                "form": key,
                # As GET /api/notes/{id}: FORM_TASKS' label, None without one
                # (`labels=False` shows the frontend's fallback to the key).
                "form_label": FORM_TASKS[key].label if labels and key in FORM_TASKS else None,
                "status": "introduced" if i == 0 else "not_introduced",
                "state": "learning",
                "due": _iso(timedelta(days=400 if i == 0 else 0)),
                "reps": 1 if i == 0 else 0,
                "lapses": 0,
            }
        )
    return cards


def _words(surfaces: list[str]) -> list[dict]:
    """The breakdown of a range (П10): {surface, lemma, form_ru,
    translation_ru} per word, from STUB_WORDS; an unknown word has lemma ""."""
    out = []
    for surface in surfaces:
        lemma, translation, form = STUB_WORDS.get(surface.casefold(), ("", "", ""))
        out.append(
            {"surface": surface, "lemma": lemma, "form_ru": form, "translation_ru": translation}
        )
    return out


def _note(
    lemma: str,
    translation: str,
    deck_id: str | None,
    *,
    kind: str = "word",
    pos: str | None = "noun",
    example_fi: str = "",
    example_ru: str = "",
    puhekieli: str | None = None,
    forms: bool = False,
    reviewed: bool = False,
    labels: bool = True,
    words: list[dict] | None = None,
    note_ru: str = "",
    is_idiom: bool | None = None,
) -> dict:
    principal = (
        {key: pattern.format(lemma) for key, pattern in NOUN_FORMS.items()} if forms else None
    )
    return {
        "kind": kind,
        "lemma": lemma,
        "pos": pos,
        "translation_ru": translation,
        "example_fi": example_fi,
        "example_ru": example_ru,
        "puhekieli": puhekieli,
        "forms": principal,
        "forms_verified": forms,
        "deck_id": deck_id,
        "cards": _cards(pos, principal, reviewed=reviewed, labels=labels),
        # П10: a phrase's breakdown and note (from the note's meta).
        "words": words or [],
        "note_ru": note_ru,
        "is_idiom": is_idiom,
    }


def _seed() -> tuple[dict[str, dict], list[dict]]:
    decks = {
        "d-general": {"id": "d-general", "name": GENERAL, "chapter": None},
        CHAPTER_DECK: {
            "id": CHAPTER_DECK,
            "name": CHAPTER_NAME,
            "chapter": {"id": CHAPTER_ID, "book_title": BOOK_TITLE, "number": 1},
        },
        # The book was deleted: decks.chapter_id is NULL, chapter is null.
        "d-orphan": {"id": "d-orphan", "name": "Старая книга - гл.3", "chapter": None},
        "d-big": {"id": "d-big", "name": "Большая колода", "chapter": None},
    }
    notes = [
        _note(
            "talo",
            "дом",
            "d-general",
            example_fi="Hän lähti talosta aikaisin aamulla.",
            example_ru="Он ушёл из дома рано утром.",
            forms=True,
            reviewed=True,
        ),
        # Without form_label (a server before П8 8.5.5): the form keys show.
        _note(
            "äiti", "мама", "d-general", example_fi="Äiti tuli kotiin.", forms=True, labels=False
        ),
        _note("pää", "голова", "d-general"),
        _note("hyvä", "хороший", "d-general", pos="adj"),
        _note(
            "mennä",
            "идти",
            "d-general",
            pos="verb",
            puhekieli="mennää",
            example_fi="Me mennään kotiin.",
            example_ru="Мы идём домой.",
        ),
        _note("nähdä", "видеть", "d-general", pos="verb", example_fi="Kukaan ei nähnyt."),
        _note("olla kotona", "быть дома", "d-general", pos=None),
        _note("talo", "дом, здание", CHAPTER_DECK, example_fi="Talon ovi oli auki.", forms=True),
        _note("aamu", "утро", CHAPTER_DECK, reviewed=True),
        _note("lähteä", "уходить", CHAPTER_DECK, pos="verb"),
        # A phrase from the book (П9): no pos, no forms, no inflection cards.
        _note(
            "pitää kiinni jostakin",
            "держаться за что-то",
            CHAPTER_DECK,
            kind="pattern",
            pos=None,
            example_fi="– Pidä kiinni kaiteesta!",
            example_ru="– Держись за перила!",
            words=_words(["Pidä", "kiinni"]),
            is_idiom=True,
        ),
        # A free combination (П10), as in the text, with its breakdown and
        # note. In "Общая", so the chapter's ➕ on it still saves.
        _note(
            "vilahtelevista kuvista",
            "от мелькающих картинок",
            "d-general",
            kind="pattern",
            pos=None,
            example_fi=CHAPTER_TEXT[4][0].split(" Hän ei")[0],
            example_ru=CHAPTER_TEXT[4][1][0],
            words=_words(["vilahtelevista", "kuvista"]),
            note_ru=VILAHTELEVISTA_NOTE,
            is_idiom=False,
        ),
        _note("ääni", "звук, голос", "d-orphan"),
        _note("Äänekoski", "Ээнекоски (город)", "d-orphan", pos="propn"),
        # A note from before decks (deck_id NULL): only the search sees it.
        _note("kissa", "кошка", None),
    ]
    notes += [
        _note(f"sana{i:03d}", f"слово номер {i}", "d-big", reviewed=i % 3 == 0)
        for i in range(1, 131)
    ]
    return decks, notes


@dataclass
class DecksState:
    llm_delay: float = 1.5
    llm_mode: str = "ok"
    delete_delay: float = 0.4
    decks: dict[str, dict] = field(default_factory=dict)
    notes: dict[str, dict] = field(default_factory=dict)
    ids: count = field(default_factory=lambda: count(1))
    calls: list[tuple[str, str, dict]] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def reset(self) -> None:
        self.decks, seed = _seed()
        self.notes = {}
        # Seeded oldest first: the last one is the newest.
        for note in seed:
            self.add_note(note)

    def add_note(self, note: dict) -> dict:
        seq = next(self.ids)
        note = {**note, "id": note.get("id") or f"n{seq}", "created": seq}
        self.notes[note["id"]] = note
        return note


DECKS_STATE = web.AppKey("decks_stub_state", DecksState)


def _reason(status: int, reason: str) -> web.Response:
    return web.json_response({"reason": reason}, status=status)


async def _log(request: web.Request) -> dict:
    body = await request.json() if request.can_read_body else {}
    request.app[DECKS_STATE].calls.append((request.method, request.path_qs, body))
    print(f"{request.method} {request.path_qs} {json.dumps(body, ensure_ascii=False)}", flush=True)
    return body if isinstance(body, dict) else {}


def _now() -> datetime:
    return datetime.now(UTC)


def _deck_json(state: DecksState, deck: dict) -> dict:
    cards = [
        card
        for note in state.notes.values()
        if note["deck_id"] == deck["id"]
        for card in note["cards"]
    ]
    introduced = [card for card in cards if card["status"] == "introduced"]
    now = _now()
    return {
        "id": deck["id"],
        "name": deck["name"],
        "notes": sum(1 for note in state.notes.values() if note["deck_id"] == deck["id"]),
        "due": sum(1 for card in introduced if datetime.fromisoformat(card["due"]) <= now),
        "introduced": len(introduced),
        "not_introduced": len(cards) - len(introduced),
        "chapter": deck["chapter"],
    }


def _deck_ref(state: DecksState, note: dict, *, chapter: bool) -> dict | None:
    deck = state.decks.get(note["deck_id"]) if note["deck_id"] else None
    if deck is None:
        return None
    ref = {"id": deck["id"], "name": deck["name"]}
    if chapter:
        ref["chapter"] = deck["chapter"]
    return ref


def _note_detail(state: DecksState, note: dict) -> dict:
    return {
        "id": note["id"],
        "kind": note["kind"],
        "lemma": note["lemma"],
        "pos": note["pos"],
        "translation_ru": note["translation_ru"],
        "example_fi": note["example_fi"],
        "example_ru": note["example_ru"],
        "puhekieli": note["puhekieli"],
        "forms": note["forms"],
        "forms_verified": note["forms_verified"],
        "deck": _deck_ref(state, note, chapter=True),
        "cards": note["cards"],
        "words": note["words"],
        "note_ru": note["note_ru"],
        "is_idiom": note["is_idiom"],
    }


def _deck_or_404(request: web.Request) -> dict:
    deck = request.app[DECKS_STATE].decks.get(request.match_info["deck_id"])
    if deck is None:
        raise web.HTTPNotFound(text='{"reason": "not_found"}', content_type="application/json")
    return deck


def _note_or_404(request: web.Request) -> dict:
    note = request.app[DECKS_STATE].notes.get(request.match_info["note_id"])
    if note is None:
        raise web.HTTPNotFound(text='{"reason": "not_found"}', content_type="application/json")
    return note


def _deck_name(body: dict) -> str | None:
    name = body.get("name")
    if not isinstance(name, str):
        return None
    name = name.strip()
    return name if 1 <= len(name) <= DECK_NAME_MAX else None


# --- decks --------------------------------------------------------------------


async def list_decks(request: web.Request) -> web.Response:
    state = request.app[DECKS_STATE]
    await _log(request)
    if not state.decks:
        # Like the bot: no decks at all makes "Общая".
        deck_id = f"d{next(state.ids)}"
        state.decks[deck_id] = {"id": deck_id, "name": GENERAL, "chapter": None}
    return web.json_response({"decks": [_deck_json(state, deck) for deck in state.decks.values()]})


async def create_deck(request: web.Request) -> web.Response:
    state = request.app[DECKS_STATE]
    name = _deck_name(await _log(request))
    if name is None:
        return _reason(422, "bad_name")
    deck_id = f"d{next(state.ids)}"
    state.decks[deck_id] = {"id": deck_id, "name": name, "chapter": None}
    return web.json_response({"deck": _deck_json(state, state.decks[deck_id])})


async def rename_deck(request: web.Request) -> web.Response:
    state = request.app[DECKS_STATE]
    body = await _log(request)
    deck = _deck_or_404(request)
    name = _deck_name(body)
    if name is None:
        return _reason(422, "bad_name")
    deck["name"] = name
    return web.json_response({"deck": _deck_json(state, deck)})


async def delete_deck(request: web.Request) -> web.Response:
    state = request.app[DECKS_STATE]
    await _log(request)
    async with state.lock:
        deck = _deck_or_404(request)
        doomed = [nid for nid, note in state.notes.items() if note["deck_id"] == deck["id"]]
        for note_id in doomed:
            del state.notes[note_id]
        del state.decks[deck["id"]]
    return web.json_response({"deleted_notes": len(doomed)})


def _int_param(request: web.Request, name: str, default: int) -> int:
    raw = request.query.get(name, "")
    if raw == "":
        return default
    if not raw.isdigit():
        raise web.HTTPBadRequest(text='{"reason": "bad_request"}', content_type="application/json")
    return int(raw)


async def deck_notes(request: web.Request) -> web.Response:
    state = request.app[DECKS_STATE]
    await _log(request)
    deck = _deck_or_404(request)
    offset = _int_param(request, "offset", 0)
    limit = max(1, min(PAGE_MAX, _int_param(request, "limit", PAGE_DEFAULT)))
    notes = sorted(
        (note for note in state.notes.values() if note["deck_id"] == deck["id"]),
        key=lambda note: -note["created"],
    )
    page = [
        {
            "id": note["id"],
            "lemma": note["lemma"],
            "translation_ru": note["translation_ru"],
            "pos": note["pos"],
        }
        for note in notes[offset : offset + limit]
    ]
    return web.json_response({"notes": page, "total": len(notes)})


# --- notes --------------------------------------------------------------------


def _rank(note: dict, q: str) -> int | None:
    """0 exact, 1 a word starts with q, 2 q anywhere, None no match."""
    fields = [note["lemma"], note["translation_ru"], note["puhekieli"] or ""]
    folded = [text.casefold() for text in fields]
    if any(text == q for text in folded):
        return 0
    if any(word.startswith(q) for text in folded for word in text.replace(",", " ").split()):
        return 1
    if any(q in text for text in folded):
        return 2
    return None


async def search_notes(request: web.Request) -> web.Response:
    state = request.app[DECKS_STATE]
    await _log(request)
    q = request.query.get("q", "").casefold()
    if len(q) < 1:
        return web.json_response({"notes": []})
    ranked = []
    for note in state.notes.values():
        rank = _rank(note, q)
        if rank is not None:
            ranked.append((rank, -note["created"], note))
    ranked.sort(key=lambda item: item[:2])
    return web.json_response(
        {
            "notes": [
                {
                    "id": note["id"],
                    "lemma": note["lemma"],
                    "translation_ru": note["translation_ru"],
                    "deck": _deck_ref(state, note, chapter=False),
                }
                for _, _, note in ranked[:SEARCH_MAX]
            ]
        }
    )


async def get_note(request: web.Request) -> web.Response:
    state = request.app[DECKS_STATE]
    await _log(request)
    return web.json_response(_note_detail(state, _note_or_404(request)))


def _clash(state: DecksState, note: dict, lemma: str, deck_id: str | None) -> bool:
    return any(
        other["id"] != note["id"]
        and other["deck_id"] == deck_id
        and other["lemma"] == lemma
        and other["pos"] == note["pos"]
        for other in state.notes.values()
    )


async def edit_note(request: web.Request) -> web.Response:
    state = request.app[DECKS_STATE]
    body = await _log(request)
    note = _note_or_404(request)
    if "translation_ru" in body:
        value = body["translation_ru"]
        if not isinstance(value, str) or not value.strip():
            return _reason(400, "bad_request")
        note["translation_ru"] = value.strip()
        return web.json_response({"note": _note_detail(state, note)})
    value = body.get("lemma")
    if not isinstance(value, str) or not value.strip():
        return _reason(400, "bad_request")
    lemma = value.strip()
    # Checked before the model call, like the bot's lemma edit.
    if _clash(state, note, lemma, note["deck_id"]):
        return web.json_response({"reason": "duplicate", "lemma": lemma}, status=409)
    failure = LLM_MODES[state.llm_mode]
    if failure == (503, "no_openai"):
        return _reason(*failure)
    await asyncio.sleep(state.llm_delay)
    if failure is not None:
        return _reason(*failure)
    if request.match_info["note_id"] not in state.notes:
        return _reason(404, "not_found")
    if _clash(state, note, lemma, note["deck_id"]):
        return web.json_response({"reason": "duplicate", "lemma": lemma}, status=409)
    note["lemma"] = lemma
    return web.json_response({"note": _note_detail(state, note)})


async def move_note(request: web.Request) -> web.Response:
    state = request.app[DECKS_STATE]
    body = await _log(request)
    note = _note_or_404(request)
    target = state.decks.get(body.get("deck_id"))
    if target is None:
        return _reason(404, "not_found")
    if note["deck_id"] == target["id"]:
        return web.json_response({"note": _note_detail(state, note)})
    if _clash(state, note, note["lemma"], target["id"]):
        return _reason(409, "duplicate_in_target")
    note["deck_id"] = target["id"]
    return web.json_response({"note": _note_detail(state, note)})


async def delete_note(request: web.Request) -> web.Response:
    state = request.app[DECKS_STATE]
    await _log(request)
    async with state.lock:
        await asyncio.sleep(state.delete_delay)
        note = _note_or_404(request)
        del state.notes[note["id"]]
    return web.Response(status=204)


async def note_tts(request: web.Request) -> web.Response:
    body = await _log(request)
    note = _note_or_404(request)
    what = body.get("what")
    if what not in ("lemma", "example"):
        return _reason(400, "bad_request")
    if what == "example" and not note["example_fi"]:
        return _reason(404, "no_example")
    return web.Response(body=_beep_wav(), content_type="audio/wav")


# --- the chapter behind "📖 Открыть главу", the phrases, the stub's switches --


def _chapter_json() -> dict:
    return {
        "id": CHAPTER_ID,
        "number": 1,
        "part": None,
        "title": "Aamu",
        "book": {
            "id": "b-1",
            "title": BOOK_TITLE,
            "kind": "book",
            "source_lang": "ru",
            "folder_id": BOOKS_FOLDER_ID,
        },
        "paragraphs": [split_words(text) for text, _ in CHAPTER_TEXT],
        "next": None,
    }


# --- П11 Т1: folders and a Finnish text, in the contract's shapes (the front
# side, texts-ui, extends this) -----------------------------------------------

INBOX_ID = "f-inbox"
BOOKS_FOLDER_ID = "f-books"
YKI_ID = "f-yki"
TEXT_ID = "t-1"
TEXT_CHAPTER_ID = "tch-1"
TEXT_PARAGRAPHS = [
    "Kela maksaa asumistukea, jos tulot ovat pienet. Hakemus tehdään verkossa.",
    "Hän asuu Helsingissä. Hän on opettaja ja käy töissä joka päivä.",
    "Talo on vanha, mutta se on kaunis.",
]


def _texts() -> dict[str, dict]:
    chapter = {"number": 1, "part": None, "title": "", "status": "done"}
    return {
        TEXT_ID: {
            "id": TEXT_ID,
            "kind": "text",
            "title": "Пособие на жильё от Kela",
            "source_lang": "fi",
            "folder_id": INBOX_ID,
            "created_at": "2026-12-04T10:00:00+00:00",
            "chapters": [{"id": TEXT_CHAPTER_ID, **chapter}],
        },
        "b-1": {
            "id": "b-1",
            "kind": "book",
            "title": BOOK_TITLE,
            "source_lang": "ru",
            "folder_id": BOOKS_FOLDER_ID,
            "created_at": "2026-11-20T10:00:00+00:00",
            "chapters": [{"id": CHAPTER_ID, **chapter, "title": "Aamu"}],
        },
    }


def _folders() -> list[dict]:
    texts = _texts().values()
    return [
        {
            "id": folder_id,
            "name": name,
            "is_inbox": folder_id == INBOX_ID,
            "texts": sum(1 for t in texts if t["folder_id"] == folder_id),
            "deck_id": None,
        }
        for folder_id, name in [
            (INBOX_ID, "📥 Входящие"),
            (BOOKS_FOLDER_ID, "📚 Книги"),
            (YKI_ID, "YKI"),
        ]
    ]


async def folders(request: web.Request) -> web.Response:
    await _log(request)
    return web.json_response({"folders": _folders()})


async def folder_texts(request: web.Request) -> web.Response:
    await _log(request)
    folder = next((f for f in _folders() if f["id"] == request.match_info["folder_id"]), None)
    if folder is None:
        return _reason(404, "not_found")
    texts = [t for t in _texts().values() if t["folder_id"] == folder["id"]]
    return web.json_response({"folder": folder, "texts": texts})


async def get_text(request: web.Request) -> web.Response:
    await _log(request)
    text = _texts().get(request.match_info["text_id"])
    if text is None:
        return _reason(404, "not_found")
    return web.json_response({"text": text})


def _text_chapter_json() -> dict:
    return {
        "id": TEXT_CHAPTER_ID,
        "number": 1,
        "part": None,
        "title": "",
        "book": {
            "id": TEXT_ID,
            "title": _texts()[TEXT_ID]["title"],
            "kind": "text",
            "source_lang": "fi",
            "folder_id": INBOX_ID,
        },
        "paragraphs": [split_words(text) for text in TEXT_PARAGRAPHS],
        "prev": None,
        "next": None,
    }


async def chapter(request: web.Request) -> web.Response:
    await _log(request)
    if request.match_info["chapter_id"] == TEXT_CHAPTER_ID:
        return web.json_response(_text_chapter_json())
    if request.match_info["chapter_id"] != CHAPTER_ID:
        return _reason(404, "not_found")
    return web.json_response(_chapter_json())


def _phrase_range(body: dict) -> tuple[int, int, int, int] | web.Response:
    """(paragraph, start, end, the sentence's index) of a valid phrase
    address, else the server's error (reader-phrase-api): 400 with no body
    for bad types, 404 another chapter, 422 no such paragraph, 400 bad_range
    unless 2 to 5 words (start, end inclusive) of one sentence."""
    paragraph, start, end = body.get("paragraph"), body.get("start"), body.get("end")
    if not isinstance(body.get("chapter_id"), str) or not all(
        isinstance(v, int) and not isinstance(v, bool) for v in (paragraph, start, end)
    ):
        return web.Response(status=400)
    if body["chapter_id"] != CHAPTER_ID:
        return _reason(404, "not_found")
    if not 0 <= paragraph < len(CHAPTER_TEXT):
        return _reason(422, "no_paragraph")
    text = CHAPTER_TEXT[paragraph][0]
    words = split_words(text)[1::2]
    bad = _reason(400, "bad_range")
    if not (0 <= start < end < len(words)):
        return bad
    if not PHRASE_MIN_WORDS <= end - start + 1 <= PHRASE_MAX_WORDS:
        return bad
    sentence = sentence_of_word(text, start)
    if sentence is None or sentence != sentence_of_word(text, end):
        return bad
    return paragraph, start, end, split_sentences(text).index(sentence)


def _phrase_note(state: DecksState, phrase_fi: str) -> dict | None:
    return next(
        (
            note
            for note in state.notes.values()
            if note["kind"] == "pattern"
            and note["deck_id"] == CHAPTER_DECK
            and note["lemma"] == phrase_fi
        ),
        None,
    )


def _surface(paragraph: int, start: int, end: int) -> str:
    """Words start..end of a paragraph as they stand, the gaps between them
    (commas too) included."""
    pieces = split_words(CHAPTER_TEXT[paragraph][0])
    return "".join(pieces[2 * start + 1 : 2 * end + 2])


def _phrase(paragraph: int, start: int, end: int, sentence: int) -> dict:
    """/api/phrase v2 (П10): a set phrase in its dictionary form, a free
    combination as in the text (the first letter lowered when the stub
    "knows" the word), a breakdown per word, a note and the 💡 pick."""
    words = split_words(CHAPTER_TEXT[paragraph][0])[1::2][start : end + 1]
    surface = _surface(paragraph, start, end)
    known = PHRASES.get(tuple(word.casefold() for word in words), {})
    phrase_fi = known.get("phrase_fi")
    if phrase_fi is None:
        first = words[0]
        lower = STUB_WORDS.get(first.casefold(), ("",))[0] != ""
        phrase_fi = first[0].lower() + surface[1:] if lower and first[0].isupper() else surface
    suggestion = None
    if "suggestion" in known:
        s_start, s_end, phrase_ru = known["suggestion"]
        suggestion = {
            "start": s_start,
            "end": s_end,
            "surface": _surface(paragraph, s_start, s_end),
            "phrase_ru": phrase_ru,
        }
    ru = CHAPTER_TEXT[paragraph][1]
    return {
        "phrase_fi": phrase_fi,
        "surface": surface,
        "translation_ru": known.get("translation_ru", "сочетание без перевода (заглушка)"),
        "is_idiom": known.get("is_idiom", False),
        "sentence_ru": ru[min(sentence, len(ru) - 1)],
        "unknown_words": [word for word in words if word.casefold() in UNKNOWN_WORDS],
        "words": _words(words),
        "note_ru": known.get("note_ru", ""),
        "suggestion": suggestion,
    }


async def phrase(request: web.Request) -> web.Response:
    state = request.app[DECKS_STATE]
    found = _phrase_range(await _log(request))
    if isinstance(found, web.Response):
        return found
    failure = LLM_MODES[state.llm_mode]
    if failure == (503, "no_openai"):
        return _reason(*failure)
    await asyncio.sleep(state.llm_delay)
    if failure is not None:
        return _reason(*failure)
    answer = _phrase(*found)
    answer["in_deck"] = _phrase_note(state, answer["phrase_fi"]) is not None
    return web.json_response(answer)


async def phrase_cards(request: web.Request) -> web.Response:
    state = request.app[DECKS_STATE]
    found = _phrase_range(await _log(request))
    if isinstance(found, web.Response):
        return found
    answer = _phrase(*found)
    async with state.lock:
        if _phrase_note(state, answer["phrase_fi"]) is not None:
            return web.json_response({"status": "duplicate", "deck": CHAPTER_NAME})
        paragraph, _, _, sentence = found
        text = CHAPTER_TEXT[paragraph][0]
        start, end = split_sentences(text)[sentence]
        state.add_note(
            _note(
                answer["phrase_fi"],
                answer["translation_ru"],
                CHAPTER_DECK,
                kind="pattern",
                pos=None,
                example_fi=text[start:end],
                example_ru=answer["sentence_ru"],
                words=answer["words"],
                note_ru=answer["note_ru"],
                is_idiom=answer["is_idiom"],
            )
        )
    return web.json_response({"status": "saved", "deck": CHAPTER_NAME})


async def phrase_tts(request: web.Request) -> web.Response:
    found = _phrase_range(await _log(request))
    if isinstance(found, web.Response):
        return found
    return web.Response(body=_beep_wav(), content_type="audio/wav")


async def set_llm(request: web.Request) -> web.Response:
    mode = request.match_info["mode"]
    if mode not in LLM_MODES:
        return web.Response(status=404, text=f"modes: {', '.join(LLM_MODES)}\n")
    request.app[DECKS_STATE].llm_mode = mode
    return web.Response(text=f"the lemma edit and /api/phrase now answer: {mode}\n")


async def undelete(request: web.Request) -> web.Response:
    request.app[DECKS_STATE].reset()
    return web.Response(text="decks and words are back to the seed\n")


def make_decks_stub_app(
    *, llm_delay: float = 1.5, llm_mode: str = "ok", delete_delay: float = 0.4, **learn
) -> web.Application:
    app = make_stub_app(**learn)
    state = DecksState(llm_delay=llm_delay, llm_mode=llm_mode, delete_delay=delete_delay)
    state.reset()
    app[DECKS_STATE] = state
    # The books tab lists the chapter: the way in for the phrase drag (П9).
    app[BOOKS] = [
        {
            "id": "b-1",
            "title": BOOK_TITLE,
            "chapters": [
                {"id": CHAPTER_ID, "number": 1, "part": None, "title": "Aamu", "status": "done"}
            ],
        }
    ]
    app.router.add_get("/stub/llm/{mode}", set_llm)
    app.router.add_get("/stub/undelete", undelete)
    app.router.add_get("/api/chapters/{chapter_id}", chapter)
    app.router.add_get("/api/folders", folders)
    app.router.add_get("/api/folders/{folder_id}/texts", folder_texts)
    app.router.add_get("/api/texts/{text_id}", get_text)
    app.router.add_get("/api/decks", list_decks)
    app.router.add_post("/api/decks", create_deck)
    app.router.add_patch("/api/decks/{deck_id}", rename_deck)
    app.router.add_delete("/api/decks/{deck_id}", delete_deck)
    app.router.add_get("/api/decks/{deck_id}/notes", deck_notes)
    # Before /api/notes/{note_id}: routes match in the order they are added.
    app.router.add_get("/api/notes/search", search_notes)
    app.router.add_get("/api/notes/{note_id}", get_note)
    app.router.add_patch("/api/notes/{note_id}", edit_note)
    app.router.add_delete("/api/notes/{note_id}", delete_note)
    app.router.add_post("/api/notes/{note_id}/move", move_note)
    app.router.add_post("/api/notes/{note_id}/tts", note_tts)
    app.router.add_post("/api/phrase", phrase)
    app.router.add_post("/api/phrase/cards", phrase_cards)
    app.router.add_post("/api/phrase/tts", phrase_tts)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--llm-delay", type=float, default=1.5, help="seconds a lemma edit takes")
    parser.add_argument("--llm-mode", choices=sorted(LLM_MODES), default="ok")
    parser.add_argument("--delete-delay", type=float, default=0.4, help="seconds a delete takes")
    args = parser.parse_args()
    app = make_decks_stub_app(
        llm_delay=args.llm_delay, llm_mode=args.llm_mode, delete_delay=args.delete_delay
    )
    print(f"http://localhost:{args.port}/?screen=decks", flush=True)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
