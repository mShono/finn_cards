"""Wrapper over uralicNLP. The FST generates word forms; nothing here invents them.

generate_forms() never returns an unverified guess: if the FST gives one
candidate, that candidate is used; if it gives several, they are reported
as ambiguous rather than silently taking the first one - the first candidate
uralicNLP returns is often archaic or colloquial (e.g. "oon" before "olen").
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

from uralicNLP import uralicApi

logger = logging.getLogger(__name__)

LANG = "fin"

# uralicNLP caches loaded FST models in module-level dicts with no lock
# (check-then-set on generator_cache/analyzer_cache). Two concurrent calls
# before the cache is warm both load the same model - each load peaks at
# ~260MB, which is significant on a small VPS. Serialize our own calls into
# the library so a cold cache only pays that cost once.
_FST_LOCK = threading.Lock()

POS_TAG = {
    "verbi": "+V",
    "substantiivi": "+N",
    "adjektiivi": "+A",
}

VERB_FORMS = {
    "preesens_1s": "+Act+Ind+Prs+Sg1",
    "preesens_3s": "+Act+Ind+Prs+Sg3",
    "imperfekti_3s": "+Act+Ind+Prt+Sg3",
    "konditionaali_1s": "+Act+Cond+Sg1",
    # Ambiguous for the same verbs preesens_1s already is (olla, tulla,
    # mennä, tarvita - the FST offers the colloquial "mee" beside "mene"),
    # so it costs no note its inflection card: those go through the same
    # LLM tie-break in ingest.resolve_note_forms().
    "imperatiivi_2s": "+Act+Imprt+Sg2",
    "nut_partisiippi": "+Act+PrfPrc+Sg+Nom",
    "passiivi": "+Pss+Ind+Prs+Pe4",
}

NOMINAL_FORMS = {
    "nominatiivi": "+Sg+Nom",
    "genetiivi": "+Sg+Gen",
    "partitiivi": "+Sg+Par",
    "illatiivi": "+Sg+Ill",
    "inessiivi": "+Sg+Ine",
    "elatiivi": "+Sg+Ela",
    "adessiivi": "+Sg+Ade",
    "ablatiivi": "+Sg+Abl",
    "allatiivi": "+Sg+All",
    "essiivi": "+Sg+Ess",
    "translatiivi": "+Sg+Tra",
    "monikon_genetiivi": "+Pl+Gen",
    "monikon_partitiivi": "+Pl+Par",
}

# FST POS tag -> our vocabulary (cards/schema.json $defs/pos). Checked as
# exact "+"-separated components, not substrings, so "+A" never matches
# inside "+Adv".
FST_TAG_TO_POS = {
    "V": "verbi",
    "N": "substantiivi",
    "A": "adjektiivi",
    "Adv": "adverbi",
    "Pron": "pronomini",
    "Num": "numeraali",
    "Pr": "prepositio",
    "Po": "postpositio",
    "CS": "konjunktio",
    "CC": "konjunktio",
    "Interj": "interjektio",
    "Pcle": "partikkeli",
}


def forms_for_pos(pos: str) -> dict[str, str]:
    if pos == "verbi":
        return VERB_FORMS
    if pos in ("substantiivi", "adjektiivi"):
        return NOMINAL_FORMS
    raise ValueError(f"no principal-forms table for pos={pos!r}")


@dataclass
class FormsResult:
    principal_forms: dict[str, str]
    ambiguous: dict[str, list[str]]
    forms_source: str  # "fst" | "fst+llm" | "llm" - see cards/schema.json $defs/formsSource
    forms_verified: bool


def generate_forms(lemma: str, pos: str) -> FormsResult:
    """Resolve every principal form of `pos` via the FST, without guessing on ambiguity."""
    start = time.monotonic()
    tag_prefix = POS_TAG.get(pos)
    if tag_prefix is None:
        raise ValueError(f"no FST tag for pos={pos!r}")

    resolved: dict[str, str] = {}
    ambiguous: dict[str, list[str]] = {}
    any_ambiguous = False
    any_missing = False

    for name, suffix in forms_for_pos(pos).items():
        query = f"{lemma}{tag_prefix}{suffix}"

        # dictionary_forms=True can itself return more than one candidate
        # (e.g. hampaitten/hampaiden are both standard literary plural
        # genitives with equal FST weight) - fall back to the plain query
        # only when it gave nothing, never to break a tie.
        with _FST_LOCK:
            candidates = _dedupe(
                w for w, _weight in uralicApi.generate(query, LANG, dictionary_forms=True)
            )
            if not candidates:
                candidates = _dedupe(w for w, _weight in uralicApi.generate(query, LANG))

        if len(candidates) == 1:
            resolved[name] = candidates[0]
        elif len(candidates) > 1:
            ambiguous[name] = candidates
            any_ambiguous = True
        else:
            any_missing = True

    if any_missing:
        source = "llm"
    elif any_ambiguous:
        source = "fst+llm"
    else:
        source = "fst"

    duration_ms = int((time.monotonic() - start) * 1000)
    logger.debug(
        "event=fst.resolve lemma=%s pos=%s forms_source=%s resolved=%d ambiguous=%d "
        "missing=%s duration_ms=%d",
        lemma,
        pos,
        source,
        len(resolved),
        len(ambiguous),
        any_missing,
        duration_ms,
    )

    return FormsResult(
        principal_forms=resolved,
        ambiguous=ambiguous,
        forms_source=source,
        forms_verified=not any_ambiguous and not any_missing,
    )


def lemmatize(word: str) -> list[str]:
    """Distinct dictionary forms `word` can be an inflection of.

    A reading for a compound splits into components at "Cmp#" (e.g.
    "koti+N+Sg+Nom+Cmp#kaupunki+N+Sg+Ine"); the lemma is each component's
    own head joined back together ("kotikaupunki"), not just the text
    before the reading's first "+" ("koti"). Some compounds (e.g.
    "keittiöpöytä") have no whole-word entry at all - only the Cmp# split -
    so skipping the join would silently return a wrong, truncated lemma
    instead of the real one.
    """
    lemmas: list[str] = []
    with _FST_LOCK:
        readings = uralicApi.analyze(word, LANG)
    for reading, _weight in readings:
        lemma = _reading_lemma(reading)
        if lemma not in lemmas:
            lemmas.append(lemma)
    return lemmas


def analyze(word: str) -> list[str]:
    """The FST's raw readings of `word`, distinct, in its order - e.g.
    "juosta+V+Act+PrsPrc+Sg+Nom" and "juokseva+A+Sg+Nom" for "juokseva".
    For callers that need the tags, not just the lemma (the reader's
    phrase breakdown tells a participle from an adjective by them)."""
    with _FST_LOCK:
        readings = uralicApi.analyze(word, LANG)
    return _dedupe(reading for reading, _weight in readings)


def reading_lemma(reading: str) -> str:
    """The dictionary form one reading of analyze() belongs to."""
    return _reading_lemma(reading)


def pos_set_for_lemma(lemma: str) -> set[str]:
    """Parts of speech the FST allows for *this lemma*, not for this string.

    generate_forms() needs the right class tag (+A for adjectives, +N for
    nouns) - on the wrong one the FST silently returns nothing. Analyzing
    the bare string is not enough to find it, because the analysis mixes in
    readings belonging to other lemmas: "tuli" analyzes both as
    "tulla+V+Act+Ind+Prt+Sg3" (the past tense of "tulla") and as
    "tuli+N+Sg+Nom" ("fire"), so the string can be "verbi" even though the
    lemma "tuli" is only ever a noun - and generate_forms("tuli", "verbi")
    then silently produces nothing. Keeping only the readings whose own
    lemma is `lemma` is what separates the two questions.

    Returns a set on purpose. Every reading here carries FST weight 0.0, so
    their order is not a ranking and must never be used to pick one: a lemma
    with several genuinely different parts of speech ("hakea" is both the
    verb "to fetch" and a noun) is a question about the sentence, which the
    FST has never seen. The caller decides; this function only bounds the
    choice.
    """
    with _FST_LOCK:
        readings = uralicApi.analyze(lemma, LANG)

    own = [reading for reading, _weight in readings if _reading_lemma(reading) == lemma]

    # A lexicalized whole-word reading states the real class. A Cmp# reading
    # tags each component with its own class, which need not be the
    # compound's: "sinivalkoinen" is only an adjective, but its Cmp# split
    # starts with the noun "sini". So Cmp# readings only stand in for
    # compounds that have no whole-word entry at all ("keittiöpöytä"). There
    # the class is the head's, i.e. the last component -
    # "keittiö+N+Sg+Nom+Cmp#pöytä+N+Sg+Nom" is a noun because of "pöytä",
    # not because of "keittiö".
    whole_word = {
        pos for pos in (_reading_pos(r) for r in own if "Cmp#" not in r) if pos is not None
    }
    if whole_word:
        return whole_word
    return {
        pos
        for pos in (_reading_pos(r.split("Cmp#")[-1]) for r in own if "Cmp#" in r)
        if pos is not None
    }


def _reading_lemma(reading: str) -> str:
    """The dictionary form one FST reading belongs to - see lemmatize()."""
    return "".join(segment.split("+", 1)[0] for segment in reading.split("Cmp#"))


def _reading_pos(reading: str) -> str | None:
    """First tag of one reading that names a part of speech, in our vocabulary."""
    for part in reading.split("+")[1:]:
        pos = FST_TAG_TO_POS.get(part)
        if pos:
            return pos
    return None


def _dedupe(items) -> list[str]:
    seen: list[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen
