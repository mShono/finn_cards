"""Which language a message or a file is in - without a model (plan
2026-11-20-kirjakaveri-reader, "П11", Т2).

Cyrillic means Russian. Otherwise the Finnish FST decides: the share of
the words it knows. A Finnish sentence scores 1.0 or close - names
included, omorfi knows Kalle, Turku and Virtanen; an English one scores
0.1-0.45 (the FST knows "a", "me", "on", "no", "live" as Finnish strings);
Swedish, German and Estonian about 0.2. FINNISH_SHARE sits in the gap,
high enough that an English sentence with a Finnish name or two stays
English, low enough that a Finnish one with a few loanwords, typos or an
English word stays Finnish (tests/test_lang_detect.py has the cases).

A short message (SHORT_WORDS words or fewer) is too short for a share: a
typo or puhekieli drops it to 0 or 0.67 ("kirjastosa", "Mä en tiiä"), and
"I am at home" scores 0.75 (the FST knows "I", "home" as strings). So a
short message is Finnish unless it is plainly English - at least half its
words are English function words (ENGLISH_MARKERS) that are no Finnish
words: "I am at home" 3/4, "Hi" 1/1, "Thank you" 1/2. A Finnish breakdown
of a short message is cheap and marks what the FST doesn't know (⚠️).

A longer message is judged by the share; between 0.5 and FINNISH_SHARE
(Finnish with typos, or Finnish and English mixed) the markers decide:
English only if they are at least a tenth of its words.

A word here is fst_check.words(): letters only, so numbers count for
nothing - "14.30" or "205" neither help nor hurt. A text of numbers and
emoji has no words at all (None from message_lang).

Synchronous and an FST call per distinct word: run it in a thread. A file
is judged by its first SAMPLE_WORDS words.
"""

from __future__ import annotations

import re

from kielikaveri.translate.fst_check import first_words, unknown_words, words

RUSSIAN = "ru"
FINNISH = "fi"
# Anything with Latin letters that is not Finnish: English mostly, the
# translator takes it as English (books.detect_lang).
OTHER = "en"

FINNISH_SHARE = 0.7
# Below this a longer message is not Finnish whatever its words.
MIXED_SHARE = 0.5
SAMPLE_WORDS = 400
SHORT_WORDS = 5
MIXED_MARKER_SHARE = 0.1

# English function words that are no Finnish words. Not "on", "me", "no",
# "he", "se", "olen"-like strings: those are Finnish.
ENGLISH_MARKERS = frozenset(
    [
        "i",
        "i'm",
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "you",
        "your",
        "my",
        "mine",
        "our",
        "we",
        "she",
        "they",
        "them",
        "his",
        "her",
        "its",
        "it",
        "it's",
        "this",
        "that",
        "these",
        "those",
        "what",
        "who",
        "how",
        "why",
        "where",
        "when",
        "do",
        "does",
        "did",
        "don't",
        "have",
        "has",
        "had",
        "of",
        "to",
        "at",
        "in",
        "for",
        "with",
        "from",
        "by",
        "not",
        "can",
        "will",
        "would",
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank",
        "please",
        "yes",
    ]
)

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_CYRILLIC_RUN_RE = re.compile(r"[А-Яа-яЁё]+")
_LATIN_RUN_RE = re.compile(r"[A-Za-zÅÄÖåäöŠšŽžÉé]+")


def _letters(run_re: re.Pattern[str], text: str) -> int:
    """How many letters of a kind: summed over runs, one match at a time -
    findall would list every letter of a whole book as its own string
    (~0.5 GB for 9M chars, Ф1)."""
    return sum(match.end() - match.start() for match in run_re.finditer(text))


def finnish_share(text: str) -> float | None:
    """The share of the words of `text` (the first SAMPLE_WORDS) the
    Finnish FST knows, counted per occurrence. None - no words at all."""
    found = first_words(text, SAMPLE_WORDS)
    if not found:
        return None
    unknown = set(unknown_words(" ".join(found)))
    known = sum(1 for word in found if word not in unknown)
    return known / len(found)


def english_markers(found: list[str]) -> int:
    return sum(1 for word in found if word.lower() in ENGLISH_MARKERS)


def has_cyrillic(text: str) -> bool:
    return _CYRILLIC_RE.search(text) is not None


def message_lang(text: str) -> str | None:
    """A chat message: "ru" if there is any Cyrillic at all (a Russian
    message is an instruction even when it quotes Finnish: «проверь мой
    финский: …»), "fi", "en" (not Finnish), or None for no words."""
    if has_cyrillic(text):
        return RUSSIAN
    found = words(text)
    if not found:
        return None
    markers = english_markers(found)
    if len(found) <= SHORT_WORDS:
        return OTHER if markers * 2 >= len(found) else FINNISH
    share = finnish_share(text)
    assert share is not None
    if share >= FINNISH_SHARE:
        return FINNISH
    if share >= MIXED_SHARE and markers < MIXED_MARKER_SHARE * len(found):
        return FINNISH
    return OTHER


def file_lang(text: str) -> str:
    """A .txt: "ru" when Cyrillic letters are at least as many as Latin
    ones (books.detect_lang's rule - a Russian book quotes Latin names),
    otherwise "fi" or "en" by the FST share."""
    cyrillic = _letters(_CYRILLIC_RUN_RE, text)
    latin = _letters(_LATIN_RUN_RE, text)
    if cyrillic >= latin:
        return RUSSIAN
    share = finnish_share(text)
    return FINNISH if share is not None and share >= FINNISH_SHARE else OTHER
