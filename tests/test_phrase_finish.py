"""reader/phrase.py without a server or a database (plan
2026-11-20-kirjakaveri-reader, "П9", "П10", 10.9): the phrase schema,
resolve_phrase and finish() - the server's check of the model's answer
against the chapter and the real FST. The paragraphs are made up here.
Through the API - tests/test_reader_phrase.py."""

from types import SimpleNamespace

import pytest

from kielikaveri.reader.phrase import (
    PHRASE_INSTRUCTIONS,
    PHRASE_SCHEMA,
    finish,
    marked_lemmas,
    resolve_phrase,
)


def word(surface, lemma, form_ru="", translation_ru="", is_proper=None):
    """A breakdown entry; with is_proper, the model's (v3) entry."""
    entry = {
        "surface": surface,
        "lemma": lemma,
        "form_ru": form_ru,
        "translation_ru": translation_ru,
    }
    return entry if is_proper is None else entry | {"is_proper": is_proper}


def answer(**fields) -> dict:
    """A v2 model answer: an empty breakdown, no note, no suggestion,
    unless given."""
    return {
        "is_idiom": False,
        "phrase_fi": "",
        "translation_ru": "",
        "words": [],
        "note_ru": "",
        "suggestion": None,
        "source_sentences": [0],
    } | fields


def test_the_schema_is_strict_and_asks_is_idiom_first():
    assert PHRASE_SCHEMA["required"][0] == "is_idiom"
    assert set(PHRASE_SCHEMA["required"]) == set(PHRASE_SCHEMA["properties"])
    assert PHRASE_SCHEMA["additionalProperties"] is False
    word_schema = PHRASE_SCHEMA["properties"]["words"]["items"]
    assert word_schema["required"] == [
        "surface",
        "lemma",
        "form_ru",
        "translation_ru",
        "is_proper",
    ]
    assert word_schema["properties"]["is_proper"] == {"type": "boolean"}
    assert "fst_lemmas" in PHRASE_INSTRUCTIONS
    assert "is_proper" in PHRASE_INSTRUCTIONS
    suggestion = PHRASE_SCHEMA["properties"]["suggestion"]["anyOf"]
    assert {"type": "null"} in suggestion
    (obj,) = [s for s in suggestion if s.get("type") == "object"]
    assert obj["additionalProperties"] is False
    assert set(obj["required"]) == set(obj["properties"]) == {"start", "end", "phrase_ru"}


# Made-up paragraphs; the second sentence of PARTICIPLES starts at word 4:
# Hän0 tunsi1 itsensä2 väsyneeksi3 | Juokseva4 poika5 huusi6 istuvalle7
# naiselle8 ja9 nukkuvat10 lapset11 heräsivät12
PARTICIPLES = (
    "Hän tunsi itsensä väsyneeksi. Juokseva poika huusi istuvalle naiselle, "
    "ja nukkuvat lapset heräsivät."
)


PARTICIPLES_RU = "Он чувствовал усталость. Бегущий мальчик крикнул, и дети проснулись."


# Tunsin0 hänen1 kiihottuneen2 kyselyistään3 hänen4 päässään5
# vilahtelevista6 kuvista7
VILAHTELEVISTA = "Tunsin hänen kiihottuneen kyselyistään, hänen päässään vilahtelevista kuvista."


VILAHTELEVISTA_RU = "Я чувствовал, что он возбуждён от мелькающих у него в голове картинок."


def target_of(text, source, start, end):
    chapter = SimpleNamespace(id="c", fi_paragraphs=[text], source_paragraphs=[source])
    return resolve_phrase(chapter, 0, start, end)


def cached(**fields) -> dict:
    """What the cache keeps for a phrase: the cleaned model answer."""
    result = answer(**fields)
    del result["source_sentences"]
    return result | {"sentence_ru": "—"}


def test_resolve_phrase_numbers_the_sentence_words():
    target = target_of(PARTICIPLES, PARTICIPLES_RU, 7, 8)
    assert target.words == ("istuvalle", "naiselle")
    assert target.sentence_first == 4
    assert target.sentence_words[:3] == ("Juokseva", "poika", "huusi")


def test_a_participle_lemma_is_the_verb():
    # vilahtelevista: the FST has only the participle reading of
    # vilahdella; the model's "vilahteleva" is not a lemma of it.
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 6, 7)
    shown = finish(
        target,
        cached(
            translation_ru="от мелькающих картинок",
            words=[
                word("vilahtelevista", "vilahteleva", "причастие", "мелькающих"),
                word("kuvista", "kuva", "элатив мн. ч.", "картинок"),
            ],
        ),
    )
    assert shown["phrase_fi"] == "vilahtelevista kuvista"
    assert [w["lemma"] for w in shown["words"]] == ["vilahdella", "kuva"]
    assert shown["words"][0]["form_ru"] == "причастие"
    assert shown["unknown_words"] == []


@pytest.mark.parametrize(
    ("start", "model_lemmas", "lemmas"),
    [
        # juokseva: juosta+V+Act+PrsPrc and juokseva+A - the model's
        # adjective is brought to the verb.
        (4, ["juokseva", "poika"], ["juosta", "poika"]),
        # A lemma the FST does not give: the verb wins over its adjective
        # twin and the place name "Juokseva".
        (4, ["juoksija", "poika"], ["juosta", "poika"]),
        # The model's verb stays.
        (4, ["juosta", "poika"], ["juosta", "poika"]),
        (7, ["istuva", "nainen"], ["istua", "nainen"]),
        (10, ["nukkuva", "lapsi"], ["nukkua", "lapsi"]),
    ],
)
def test_participle_to_verb(start, model_lemmas, lemmas):
    target = target_of(PARTICIPLES, PARTICIPLES_RU, start, start + 1)
    model_words = [word(s, m) for s, m in zip(target.words, model_lemmas, strict=True)]
    shown = finish(target, cached(translation_ru="x", words=model_words))
    assert [w["lemma"] for w in shown["words"]] == lemmas
    assert [w["surface"] for w in shown["words"]] == list(target.words)
    assert shown["unknown_words"] == []


def test_a_sentence_initial_capital_is_lowercased_when_the_fst_knows_the_word():
    target = target_of(PARTICIPLES, PARTICIPLES_RU, 4, 5)
    shown = finish(target, cached(translation_ru="бегущий мальчик"))
    assert target.surface == "Juokseva poika"
    assert shown["phrase_fi"] == "juokseva poika"


@pytest.mark.parametrize(
    ("text", "start", "phrase_fi"),
    [
        # Known only capitalized (a name): kept.
        ("Helsinki on kaukana.", 0, "Helsinki on"),
        # Unknown altogether: kept, and flagged.
        ("Pavlivka on kaukana.", 0, "Pavlivka on"),
        # Not the sentence's first word: as in the text.
        ("Hän näki Maija Virtasen.", 2, "Maija Virtasen"),
    ],
)
def test_a_capital_stays_otherwise(text, start, phrase_fi):
    target = target_of(text, "Текст.", start, start + 1)
    shown = finish(target, cached(translation_ru="x"))
    assert shown["phrase_fi"] == phrase_fi


def test_a_word_the_fst_does_not_know_keeps_its_surface_as_lemma():
    target = target_of("Pavlivka on kaukana.", "Павловка далеко.", 0, 1)
    shown = finish(
        target,
        cached(translation_ru="x", words=[word("Pavlivka", "Pavlivkaja"), word("on", "olla")]),
    )
    assert [w["lemma"] for w in shown["words"]] == ["Pavlivka", "olla"]
    # Once: the phrase's own check and the breakdown's are merged.
    assert shown["unknown_words"] == ["Pavlivka"]


def test_a_lemma_not_of_the_fst_shows_the_fsts_variants_without_a_warning():
    # kuvista: kuvi+N+Sg+Ela and kuva+N+Pl+Ela - "kuvat" is neither. The
    # FST knows the word, so no ⚠️ (10.9).
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 6, 7)
    shown = finish(
        target,
        cached(
            translation_ru="x",
            words=[word("vilahtelevista", "vilahdella"), word("kuvista", "kuvat")],
        ),
    )
    assert [w["lemma"] for w in shown["words"]] == ["vilahdella", "kuvi / kuva"]
    assert shown["unknown_words"] == []


def test_the_warning_is_only_for_a_word_the_fst_does_not_know():
    # kiihottumustaan: no reading at all - the one word flagged, whatever
    # the model's lemma; kasautunutta, with an invented lemma, is not.
    text = "Hän purki kasautunutta kiihottumustaan."
    target = target_of(text, "Он снимал накопившееся возбуждение.", 2, 3)
    shown = finish(
        target,
        cached(
            translation_ru="x",
            words=[word("kasautunutta", "kasautuma"), word("kiihottumustaan", "kiihottumus")],
        ),
    )
    assert [w["lemma"] for w in shown["words"]] == ["kasautua", "kiihottumustaan"]
    assert shown["unknown_words"] == ["kiihottumustaan"]


def test_the_model_is_shown_the_fsts_lemmas_of_each_marked_word():
    target = target_of("Kalle tuli kotiin. Kuvista puhuttiin.", "Текст.", 0, 1)
    assert marked_lemmas(target) == [["kalle", "Ka", "Kalli", "Kalle"], ["tulla", "tuli"]]
    target = target_of("Pavlivka on kaukana.", "Текст.", 0, 1)
    assert marked_lemmas(target) == [[], ["olla"]]


@pytest.mark.parametrize(
    ("text", "is_proper", "phrase_fi"),
    [
        # 10.9: a name the model marked keeps its capital - the FST alone
        # would lowercase it (kalle+N).
        ("Kalle tuli kotiin.", True, "Kalle tuli"),
        ("Turku on kaunis.", True, "Turku on"),
        # "Vanha" is a surname to the FST (+Prop) too: the model decides.
        ("Vanha mies istui.", False, "vanha mies"),
        ("Kalle tuli kotiin.", False, "kalle tuli"),
    ],
)
def test_a_name_at_the_sentence_start_keeps_its_capital(text, is_proper, phrase_fi):
    target = target_of(text, "Текст.", 0, 1)
    first, second = target.words
    model_words = [word(first, "x", is_proper=is_proper), word(second, "y", is_proper=False)]
    shown = finish(target, cached(translation_ru="x", words=model_words))
    assert shown["phrase_fi"] == phrase_fi
    # is_proper stays the server's: the breakdown shows the four fields.
    assert all(set(w) == {"surface", "lemma", "form_ru", "translation_ru"} for w in shown["words"])


def test_the_breakdown_follows_the_chapter_not_the_model():
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 4, 7)
    shown = finish(
        target,
        cached(
            translation_ru="x",
            # Out of order, one missing, one extra, a surface with a comma.
            words=[
                word("kuvista,", "kuva", "элатив", "картинок"),
                word("hänen", "hän", "генитив", "его"),
                word("talossa", "talo", "инессив", "в доме"),
                word("vilahtelevista", "vilahdella", "причастие", "мелькающих"),
            ],
        ),
    )
    assert shown["words"] == [
        word("hänen", "hän", "генитив", "его"),
        # Missing: the FST's lemma, when it has one only.
        word("päässään", "pää"),
        word("vilahtelevista", "vilahdella", "причастие", "мелькающих"),
        word("kuvista", "kuva", "элатив", "картинок"),
    ]
    assert shown["unknown_words"] == []


def test_a_surface_match_wins_over_the_position():
    # Marked [päässään, vilahtelevista]; the model gave [vilahtelevista, X]:
    # päässään must not take vilahtelevista's entry by position.
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 5, 6)
    shown = finish(
        target,
        cached(
            translation_ru="x",
            words=[
                word("vilahtelevista", "vilahdella", "причастие", "мелькающих"),
                word("talossa", "talo", "инессив", "в доме"),
            ],
        ),
    )
    assert shown["words"] == [
        word("päässään", "pää"),
        word("vilahtelevista", "vilahdella", "причастие", "мелькающих"),
    ]
    assert shown["unknown_words"] == []


def test_equal_lengths_fall_back_to_the_position():
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 5, 6)
    shown = finish(
        target,
        cached(
            translation_ru="x",
            words=[word("paassaan", "pää", "инессив"), word("vilahtelevista", "vilahdella")],
        ),
    )
    assert shown["words"][0] == word("päässään", "pää", "инессив")


def test_a_breakdown_the_model_skipped_comes_from_the_fst():
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 5, 7)
    shown = finish(target, cached(translation_ru="x", words=[]))
    # kuvista has two lemmas: none is guessed, both shown, nothing flagged.
    assert [w["lemma"] for w in shown["words"]] == ["pää", "vilahdella", "kuvi / kuva"]
    assert all(w["form_ru"] == w["translation_ru"] == "" for w in shown["words"])
    assert shown["unknown_words"] == []


def test_a_suggestion_maps_sentence_numbers_to_the_paragraph():
    # The second sentence: its words 0..2 are the paragraph's 4..6.
    target = target_of(PARTICIPLES, PARTICIPLES_RU, 5, 6)
    suggestion = {"start": 0, "end": 2, "phrase_ru": "бегущий мальчик кричал"}
    shown = finish(target, cached(translation_ru="x", suggestion=suggestion))
    assert shown["suggestion"] == {
        "start": 4,
        "end": 6,
        "surface": "Juokseva poika huusi",
        "phrase_ru": "бегущий мальчик кричал",
    }


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (0, 1),  # Juokseva poika: none of the selection
        (0, 3),  # up to istuvalle: naiselle left out
        (4, 6),  # naiselle, ja, nukkuvat: istuvalle left out
    ],
)
def test_a_suggestion_without_the_whole_selection_is_dropped(start, end):
    # The selection: istuvalle naiselle, the sentence's 3..4 (10.9).
    target = target_of(PARTICIPLES, PARTICIPLES_RU, 7, 8)
    suggestion = {"start": start, "end": end, "phrase_ru": "x"}
    shown = finish(target, cached(translation_ru="x", suggestion=suggestion))
    assert shown["suggestion"] is None


def test_a_wider_suggestion_in_the_first_sentence():
    target = target_of(VILAHTELEVISTA, VILAHTELEVISTA_RU, 6, 7)
    suggestion = {"start": 4, "end": 7, "phrase_ru": "мелькающие в голове картинки"}
    shown = finish(target, cached(translation_ru="x", suggestion=suggestion))
    assert shown["suggestion"] == {
        "start": 4,
        "end": 7,
        "surface": "hänen päässään vilahtelevista kuvista",
        "phrase_ru": "мелькающие в голове картинки",
    }


@pytest.mark.parametrize(
    "suggestion",
    [
        None,
        {"start": 0, "end": 9, "phrase_ru": "x"},  # past the sentence (its 9 words)
        {"start": 3, "end": 2, "phrase_ru": "x"},  # backwards
        {"start": 2, "end": 7, "phrase_ru": "x"},  # 6 words
        {"start": 2, "end": 2, "phrase_ru": "x"},  # one word
        {"start": 3, "end": 4, "phrase_ru": "x"},  # the selection itself (7..8)
        {"start": True, "end": 1, "phrase_ru": "x"},  # a bool is no word number
        {"start": 0, "end": 1, "phrase_ru": "  "},  # no Russian
    ],
)
def test_an_unusable_suggestion_is_dropped(suggestion):
    target = target_of(PARTICIPLES, PARTICIPLES_RU, 7, 8)
    shown = finish(target, cached(translation_ru="x", suggestion=suggestion))
    assert shown["suggestion"] is None


def test_five_words_are_the_most_a_suggestion_takes():
    target = target_of(PARTICIPLES, PARTICIPLES_RU, 7, 8)
    suggestion = {"start": 2, "end": 6, "phrase_ru": "x"}
    shown = finish(target, cached(translation_ru="x", suggestion=suggestion))
    assert (shown["suggestion"]["start"], shown["suggestion"]["end"]) == (6, 10)
