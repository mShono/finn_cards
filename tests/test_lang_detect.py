"""lang_detect (plan 2026-11-20-kirjakaveri-reader, "П11", Т2): the
language of a message or a .txt without a model - the real FST.

The threshold (FINNISH_SHARE 0.7) sits between what these score: Finnish
sentences 1.0 (names included), the mixed Finnish-led one ~0.9, the
English-led mix ~0.56, English 0.1-0.45, Swedish/German/Estonian ~0.2."""

import pytest

from kielikaveri.db.books import detect_lang
from kielikaveri.lang_detect import (
    FINNISH_SHARE,
    file_lang,
    finnish_share,
    message_lang,
)

FINNISH = [
    "Minä asun Helsingissä ja opiskelen suomea joka päivä.",
    "Kela maksaa asumistukea, jos tulot ovat pienet.",
    "Huomenna sataa lunta, joten ota lämmin takki mukaan.",
    # Names: omorfi knows them, they don't pull the share down.
    "Kalle ja Liisa menivät Turkuun Mattin kanssa eilen.",
    "Pekka Virtanen soitti Aleksanterille Tampereelta.",
    # Numbers are not words: they neither help nor hurt.
    "Kokous on klo 14.30 huoneessa 205.",
    # Colloquial
    "Mä oon ihan poikki, tuu huomenna",
    "talossa",
    "Hyvää huomenta",
    # Mostly Finnish with an English word
    "I live in Helsinki ja opiskelen suomea joka päivä.",
]

NOT_FINNISH = [
    "I live in Helsinki and study Finnish every day.",
    "The weather is nice today, let's go for a walk.",
    "Could you please translate this text for me?",
    "This is a test message with some words in it.",
    "Meeting at noon, bring the documents and a pen.",
    "She sells sea shells on the sea shore.",
    "hello world",
    # A Finnish start, English after: not a Finnish text.
    "Minä asun Helsingissä and I study Finnish every day.",
    # Other languages in Latin letters
    "Ich wohne in Berlin und lerne jeden Tag Deutsch.",
    "Jag bor i Helsingfors och studerar finska varje dag.",
]


@pytest.mark.parametrize("text", FINNISH)
def test_finnish_messages(text):
    assert finnish_share(text) >= FINNISH_SHARE
    assert message_lang(text) == "fi"


@pytest.mark.parametrize("text", NOT_FINNISH)
def test_not_finnish_messages(text):
    assert finnish_share(text) < FINNISH_SHARE
    assert message_lang(text) == "en"


def test_the_threshold_has_room_on_both_sides():
    finnish = min(finnish_share(text) for text in FINNISH)
    other = max(finnish_share(text) for text in NOT_FINNISH)
    assert other + 0.1 <= FINNISH_SHARE <= finnish - 0.1


@pytest.mark.parametrize(
    "text",
    [
        "Привет, как дела?",
        "проверь мой финский: Minä olen opiskellut suomea kaksi vuotta ja asun Turussa",
        "как сказать по-фински «я устала»",
        "talo - это дом?",
    ],
)
def test_any_cyrillic_is_russian(text):
    assert message_lang(text) == "ru"


@pytest.mark.parametrize("text", ["123 456 2026", "👍", "?!", "14.30"])
def test_no_words_is_none(text):
    assert finnish_share(text) is None
    assert message_lang(text) is None


# Short messages (<= 5 words): Finnish unless plainly English. The share
# misleads on them: "kirjastosa" 0.0, "Mä en tiiä" 0.67, "I am at home" 0.75.
@pytest.mark.parametrize(
    "text",
    ["kirjastosa", "Mä en tiiä", "Me ollaan tääl", "ok", "kiitos", "Hyvää huomenta", "talo is big"],
)
def test_short_messages_are_finnish_by_default(text):
    assert message_lang(text) == "fi"


@pytest.mark.parametrize("text", ["I am at home", "Hi", "Thank you", "what is this"])
def test_short_messages_with_english_function_words_are_english(text):
    assert message_lang(text) == "en"


def test_short_shares_that_misled():
    assert finnish_share("kirjastosa") == 0.0
    assert finnish_share("Mä en tiiä") < FINNISH_SHARE
    assert finnish_share("I am at home") >= FINNISH_SHARE


@pytest.mark.parametrize(
    "text, lang",
    [
        # Finnish with typos in the mixed band: no English markers - Finnish.
        ("Minä asun Helsingisä ja opiskelen suomia joka päivää kovasti nyt", "fi"),
        ("Me ollaan tääl kotona ja oottelen et sä tuut kotiin", "fi"),
        # The mixed band with English markers - English.
        ("Minä asun Helsingissä and I study Finnish every day.", "en"),
    ],
)
def test_longer_messages_in_the_mixed_band(text, lang):
    assert message_lang(text) == lang


def test_file_lang():
    russian = "Он ушёл из дома рано утром. Его звали John Smith. " * 20
    finnish = "Hän lähti kotoa aikaisin aamulla, eikä kukaan nähnyt minne. " * 20
    english = "He left home early in the morning, and nobody saw where. " * 20
    assert file_lang(russian) == "ru"
    assert file_lang(finnish) == "fi"
    assert file_lang(english) == "en"
    # A Finnish file with a Russian quote stays Finnish: the majority decides.
    assert file_lang(finnish + "«Привет»") == "fi"


def test_a_books_source_language_is_russian_or_english():
    """db.books.detect_lang: the translator's two source languages, by script."""
    assert detect_lang("Он ушёл из дома рано утром.") == "ru"
    assert detect_lang("He left the house early.") == "en"
