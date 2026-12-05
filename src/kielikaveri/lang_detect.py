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

A word here is fst_check.words(): letters only, so numbers count for
nothing - "14.30" or "205" neither help nor hurt. A text of numbers and
emoji has no words at all (None from message_lang).

Synchronous and an FST call per distinct word: run it in a thread. A file
is judged by its first SAMPLE_WORDS words.
"""

from __future__ import annotations

import re

from kielikaveri.translate.fst_check import unknown_words, words

RUSSIAN = "ru"
FINNISH = "fi"
# Anything with Latin letters that is not Finnish: English mostly, the
# translator takes it as English (books.detect_lang).
OTHER = "en"

FINNISH_SHARE = 0.7
SAMPLE_WORDS = 400

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_LATIN_RE = re.compile(r"[A-Za-zÅÄÖåäöŠšŽžÉé]")


def finnish_share(text: str) -> float | None:
    """The share of the words of `text` (the first SAMPLE_WORDS) the
    Finnish FST knows, counted per occurrence. None - no words at all."""
    found = words(text)[:SAMPLE_WORDS]
    if not found:
        return None
    unknown = set(unknown_words(" ".join(found)))
    known = sum(1 for word in found if word not in unknown)
    return known / len(found)


def message_lang(text: str) -> str | None:
    """A chat message: "ru" if there is any Cyrillic at all (a Russian
    message is an instruction even when it quotes Finnish: «проверь мой
    финский: …»), "fi", "en" (not Finnish), or None for no words."""
    if _CYRILLIC_RE.search(text):
        return RUSSIAN
    share = finnish_share(text)
    if share is None:
        return None
    return FINNISH if share >= FINNISH_SHARE else OTHER


def file_lang(text: str) -> str:
    """A .txt: "ru" when Cyrillic letters are at least as many as Latin
    ones (books.detect_lang's rule - a Russian book quotes Latin names),
    otherwise "fi" or "en" by the FST share."""
    cyrillic = len(_CYRILLIC_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    if cyrillic >= latin:
        return RUSSIAN
    share = finnish_share(text)
    return FINNISH if share is not None and share >= FINNISH_SHARE else OTHER
