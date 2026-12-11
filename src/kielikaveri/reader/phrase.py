"""A phrase picked in the reader: 2-5 words in a row, explained and saved
as a card (plan 2026-11-20-kirjakaveri-reader, "П9", "П10").

The client names the phrase by its place only - chapter, paragraph and the
first and last word's indices in fst_check.words(paragraph), both included,
as a tap names a word. The words, their sentence and the original's
paragraph come from the database (resolve_phrase): 2 to 5 words of one
sentence, or the request is refused (BadRangeError, 400).

One strict-schema call (reader_phrase v2, the lookup's model) decides
first whether the words are a set expression (is_idiom), then gives:
- a set expression in its dictionary form (verb in the infinitive, the
  government as jostakin / jotakin / johonkin) with a dictionary
  translation; a free combination is kept exactly as the book has it, with
  the translation in the same form ("от мелькающих картинок") - its
  phrase_fi is the chapter's own text, never the model's string;
- a breakdown of each marked word: lemma, the form in Russian, the word's
  translation;
- note_ru: one sentence on what governs the form, if the sentence shows it
  (a distant kiihottua jostakin);
- suggestion: a better contiguous piece of the same sentence to learn
  (2-5 words), numbered by the sentence's own words as the model was shown
  them; the server maps them to paragraph indices and drops anything out of
  the sentence, too short or long, equal to the selection or not holding
  all of it;
- which of the original's numbered sentences the Finnish one renders.

The model is shown each marked word's FST lemmas (fst_lemmas) and picks
the lemma from them, and says which words are names (is_proper: a name
keeps its sentence-initial capital).

Nothing invented reaches the user (finish): a lemma of the breakdown is
always the FST's or the word itself - the model's lemma is kept only when
the FST gives it for that word, a participle is brought to its verb
(juokseva -> juosta) when the FST has the participle reading, and any
other answer shows the FST's lemmas joined by " / ". Only a word the FST
has no reading for goes to `unknown_words` (⚠️ in the popup), as does any
word of an idiom's dictionary form the FST does not know. The answer is
kept even then - a name or a rare word can be real.

Results are cached in lookup_cache (phrase_key: model, schema version, the
phrase, its marked sentence, the original paragraph) as the model answered
them, cleaned; finish() runs on every request, so the FST checks are never
stale. Two identical requests make one call: the second waits on the
first's lock (keyed by the cache key, which the address determines) and
finds the cache filled.

➕ saves a kind="pattern" note in the chapter's deck: lemma = phrase_fi,
no part of speech and no forms (so no inflection cards), example_fi the
whole Finnish sentence, example_ru the original's sentence,
meta.surface / phrase_span / is_idiom / words / note_ru, origin
"reader_phrase". The dedup is the phrase string itself (canonical_key of a
pattern); a double ➕ queues on one lock per user and address, and the
unique index catches the rest.

Logs carry ids, word numbers, counts, cache hits, tokens and time - never
the phrase, the sentence, the breakdown or the answer. The whole path runs
with RedactBookText on (the FST check and cards_save log the words they
handle).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from finn_cards.morphology import analyze, lemmatize, reading_lemma
from kielikaveri.cards_save import DedupState, Usage, save_candidate
from kielikaveri.db.models import Book, BookChapter, LookupCache, NoteKind
from kielikaveri.llm.breaker import CallBreaker, CircuitOpenError
from kielikaveri.logging_context import user_id_var
from kielikaveri.reader.cards import CardResult, save_in_chapter_deck
from kielikaveri.reader.lookup import (
    MARK_CLOSE,
    MARK_OPEN,
    KeyedLocks,
    LookupFailedError,
    NoOriginalError,
    NoSuchWordError,
    _book_text_in_flight,
    _store,
)
from kielikaveri.reader.sentences import sentence_of_word, split_sentences, word_span
from kielikaveri.reader.warmup import Warmup
from kielikaveri.translate.fst_check import unknown_words
from kielikaveri.translate.fst_check import words as fst_words

logger = logging.getLogger(__name__)

MIN_WORDS = 2
MAX_WORDS = 5
ORIGIN = "reader_phrase"


class BadRangeError(Exception):
    """Fewer than 2 or more than 5 words, words outside the paragraph, or
    words of two sentences (400 bad_range)."""


@dataclass(frozen=True)
class PhraseTarget:
    chapter_id: str
    paragraph: int
    start: int
    end: int
    # The phrase as the book spells it: from the first word's first letter
    # to the last word's last one, the gaps between included.
    surface: str
    # The Finnish sentence, plain, and the phrase's [start, end) in it.
    sentence: str
    span: tuple[int, int]
    source_paragraph: str
    source_sentences: list[str]
    # The marked words (fst_check.words of the paragraph, start..end), the
    # sentence's words and the paragraph index of the sentence's first
    # word: the model numbers words within the sentence.
    words: tuple[str, ...] = ()
    sentence_words: tuple[str, ...] = ()
    sentence_first: int = 0

    @property
    def marked_sentence(self) -> str:
        a, b = self.span
        s = self.sentence
        return s[:a] + MARK_OPEN + s[a:b] + MARK_CLOSE + s[b:]

    @property
    def ids(self) -> str:
        """What the logs say about it: numbers only."""
        return (
            f"chapter_id={self.chapter_id} paragraph={self.paragraph} "
            f"start={self.start} end={self.end}"
        )


def resolve_phrase(chapter: BookChapter, paragraph: int, start: int, end: int) -> PhraseTarget:
    """The phrase and its contexts, from the stored chapter only. Raises
    NoSuchWordError (no such paragraph), NoOriginalError and BadRangeError."""
    fi_paragraphs = chapter.fi_paragraphs or []
    if not 0 <= paragraph < len(fi_paragraphs):
        raise NoSuchWordError("no such paragraph")
    if not MIN_WORDS <= end - start + 1 <= MAX_WORDS:
        raise BadRangeError(f"{MIN_WORDS} to {MAX_WORDS} words")
    text = fi_paragraphs[paragraph]
    first = word_span(text, start)
    last = word_span(text, end)
    if first is None or last is None:
        raise BadRangeError("outside the paragraph")
    sentence = sentence_of_word(text, start)
    if sentence is None or sentence != sentence_of_word(text, end):
        raise BadRangeError("two sentences")

    sources = chapter.source_paragraphs or []
    source = sources[paragraph] if paragraph < len(sources) else ""
    source_sentences = [source[s:e] for s, e in split_sentences(source)]
    if not source_sentences:
        raise NoOriginalError("no original paragraph")

    s_start, s_end = sentence
    return PhraseTarget(
        chapter_id=chapter.id,
        paragraph=paragraph,
        start=start,
        end=end,
        surface=text[first[0] : last[1]],
        sentence=text[s_start:s_end],
        span=(first[0] - s_start, last[1] - s_start),
        source_paragraph=source,
        source_sentences=source_sentences,
        words=tuple(fst_words(text)[start : end + 1]),
        sentence_words=tuple(fst_words(text[s_start:s_end])),
        # A sentence starts at a word or before one (a dash, a quote),
        # after whitespace: the words before it are words of the text before.
        sentence_first=len(fst_words(text[:s_start])),
    )


# --- the model ---------------------------------------------------------------------

PHRASE_SCHEMA_NAME = "reader_phrase"
_WORD_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["surface", "lemma", "form_ru", "translation_ru", "is_proper"],
    "properties": {
        "surface": {"type": "string"},
        "lemma": {"type": "string"},
        "form_ru": {"type": "string"},
        "translation_ru": {"type": "string"},
        # A name, a surname, a place (10.9): keeps a sentence-initial
        # capital. The FST cannot tell "Kalle tuli" from "Vanha mies": both
        # have a common lowercase reading beside a +Prop one.
        "is_proper": {"type": "boolean"},
    },
}
# What the breakdown shows and a card keeps (meta.words); is_proper is the
# server's own business.
_SHOWN_WORD_FIELDS = ("surface", "lemma", "form_ru", "translation_ru")
_SUGGESTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["start", "end", "phrase_ru"],
    "properties": {
        "start": {"type": "integer"},
        "end": {"type": "integer"},
        "phrase_ru": {"type": "string"},
    },
}
PHRASE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    # is_idiom first: the model decides it before the rest depends on it.
    "required": [
        "is_idiom",
        "phrase_fi",
        "translation_ru",
        "words",
        "note_ru",
        "suggestion",
        "source_sentences",
    ],
    "properties": {
        "is_idiom": {"type": "boolean"},
        "phrase_fi": {"type": "string"},
        "translation_ru": {"type": "string"},
        "words": {"type": "array", "items": _WORD_SCHEMA},
        "note_ru": {"type": "string"},
        "suggestion": {"anyOf": [_SUGGESTION_SCHEMA, {"type": "null"}]},
        "source_sentences": {"type": "array", "items": {"type": "integer"}},
    },
}

PHRASE_INSTRUCTIONS = f"""\
Ты помогаешь русскоязычной ученице (уровень B1-B2) читать финский перевод \
русской книги. Тебе присылают финское предложение, в котором несколько слов \
подряд отмечены скобками {MARK_OPEN} {MARK_CLOSE}, само отмеченное сочетание, \
все слова предложения с номерами n (с нуля), номера первого и последнего \
отмеченного слова, отмеченные слова с вариантами их словарной формы из \
морфологического словаря (marked_words, fst_lemmas) и пронумерованные \
предложения русского оригинала того же абзаца. Ответь по схеме:
- is_idiom: реши первым делом. true - устойчивое выражение: глагол с \
управлением (pitää huolta jostakin), фразеологизм, связка, которую учат \
целиком (joka tapauksessa, lähteä liikkeelle). false - свободное сочетание, \
где каждое слово значит своё: прилагательное или причастие с \
существительным (vilahtelevista kuvista), существительное с притяжательным \
местоимением или с другим существительным в генитиве (hänen päässään, talon \
ovi), глагол со своим подлежащим или с дополнением, которое он не требует \
(on tullut vieras), и подобное. true - только если сочетание записали бы в \
словарь как одно целое; если сомневаешься - false.
- phrase_fi: если is_idiom true - сочетание в словарной форме, как его \
записали бы в словаре. Глагол - в первом инфинитиве (piti -> pitää), \
остальные слова - в начальной форме, если их форму не требует сам глагол \
или выражение. Если глагол управляет падежом, а отмеченное слово только \
заполняет это место (его можно заменить любым другим), замени его \
местоимением jokin в том же падеже: jostakin, jotakin, johonkin, jollakin, \
jollekin, jonkin; для людей - jostakusta, jotakuta, jollekulle, jonkun. \
Примеры: «piti huolta lapsista» -> «pitää huolta jostakin», «seinään \
nojaten» -> «nojata johonkin». Слова, без которых выражения нет, оставь \
(pitää kiinni jostakin, lähteä liikkeelle). Только настоящие финские слова: \
без сокращений (jtk, jkn), без плюсов и окончаний через дефис. Строчными \
буквами, имена собственные - как в тексте. Если is_idiom false - отмеченные \
слова ровно как в тексте, ничего не меняя.
- translation_ru: если is_idiom true - русский эквивалент в словарной форме \
(глагол в инфинитиве). Если false - перевод отмеченного фрагмента в той \
форме, в какой он стоит в этом предложении: с тем числом, падежом и \
предлогом, которые нужны в русском предложении (vilahtelevista kuvista \
после kiihottua -> «от мелькающих картинок»), а не в начальной форме. По \
возможности возьми слова русского оригинала.
- words: по одному элементу на каждое отмеченное слово, по порядку. surface \
- слово ровно как в тексте. lemma - его словарная форма: выбирай её только \
из fst_lemmas этого слова; если список пуст - напиши свою. У причастия - \
глагол в первом инфинитиве (vilahtelevista -> vilahdella, kiihottuneen -> \
kiihottua). is_proper - true, если слово здесь имя собственное (имя, \
фамилия, название места или организации), иначе false: в «Kalle tuli» \
Kalle - true, в «Vanha mies» vanha - false. form_ru - разбор формы \
по-русски, коротко: «причастие наст. вр. \
от vilahdella, мн. ч., элатив», «инессив ед. ч., притяж. суффикс 3 л.», \
«генитив ед. ч.». translation_ru - перевод слова в этом предложении.
- note_ru: одно короткое предложение о том, что управляет формой \
сочетания, если это видно из предложения. Пример: «-sta здесь от kiihottua \
jostakin „возбуждаться от чего-то“». Если сказать нечего - пустая строка.
- suggestion: если в этом же предложении есть кусок из 2-5 слов подряд, \
который полезнее учить, чем отмеченный (например, к «vilahtelevista \
kuvista» добавить «hänen päässään» - «мелькающие в голове картинки»), дай \
start и end - номера n его первого и последнего слова из списка слов \
предложения - и phrase_ru, его перевод. Только слова подряд и только из \
этого предложения. Подсказка - это отмеченные слова, расширенные или \
сдвинутые: в ней должно быть хотя бы одно отмеченное слово, другое \
сочетание из того же предложения не предлагай. Управляющий глагол, который \
стоит далеко, в подсказку не бери - о нём скажи в note_ru. Если отмеченное \
и так хорошо, null.
- source_sentences: номера предложений оригинала, которые переводит финское \
предложение. Обычно одно, иногда два соседних.
"""

# Bumped when what the cache keeps changes without the prompt changing.
_RESULT_VERSION = "phrase-3"


def _fingerprint() -> str:
    """The schema version in the cache key: whatever the model is shown."""
    canonical = json.dumps(
        {
            "instructions": PHRASE_INSTRUCTIONS,
            "schema": PHRASE_SCHEMA,
            "result": _RESULT_VERSION,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_FINGERPRINT = _fingerprint()


def phrase_key(model: str, target: PhraseTarget) -> str:
    composite = "\n".join(
        [
            model,
            _FINGERPRINT,
            PHRASE_SCHEMA_NAME,
            target.surface,
            target.marked_sentence,
            hashlib.sha256(target.source_paragraph.encode("utf-8")).hexdigest(),
        ]
    )
    return hashlib.sha256(composite.encode("utf-8")).hexdigest()


def _clean(value: object) -> str:
    return " ".join(value.split()) if isinstance(value, str) else ""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _model_words(value: object) -> list[dict]:
    """The model's breakdown, cleaned: what is not a usable entry is left
    out (finish() fills the gap from the FST)."""
    items = value if isinstance(value, list) else []
    return [
        {key: _clean(item.get(key)) for key in _SHOWN_WORD_FIELDS}
        | {"is_proper": item.get("is_proper") is True}
        for item in items
        if isinstance(item, dict)
    ]


def _model_suggestion(value: object) -> dict | None:
    """The model's suggestion as it gave it (word numbers of the sentence);
    finish() decides whether it stands."""
    if not isinstance(value, dict):
        return None
    if not _is_int(value.get("start")) or not _is_int(value.get("end")):
        return None
    phrase_ru = _clean(value.get("phrase_ru"))
    if not phrase_ru:
        return None
    return {"start": value["start"], "end": value["end"], "phrase_ru": phrase_ru}


async def _ask_model(
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    target: PhraseTarget,
    usage: Usage,
    fst_lemmas: list[list[str]],
) -> dict:
    breaker.check(datetime.now(UTC))
    payload = {
        "sentence_fi": target.marked_sentence,
        "phrase": target.surface,
        "sentence_words": [{"n": n, "fi": word} for n, word in enumerate(target.sentence_words)],
        "marked": {
            "start": target.start - target.sentence_first,
            "end": target.end - target.sentence_first,
        },
        # 10.9: the lemma is picked from the FST's, so a word the FST knows
        # is never left without one for an invented lemma.
        "marked_words": [
            {"fi": word, "fst_lemmas": lemmas}
            for word, lemmas in zip(target.words, fst_lemmas, strict=True)
        ],
        "original_sentences": [
            {"n": number, "ru": sentence} for number, sentence in enumerate(target.source_sentences)
        ],
    }
    response = await client.responses.create(
        model=model,
        instructions=PHRASE_INSTRUCTIONS,
        input=json.dumps(payload, ensure_ascii=False),
        text={
            "format": {
                "type": "json_schema",
                "name": PHRASE_SCHEMA_NAME,
                "schema": PHRASE_SCHEMA,
                "strict": True,
            }
        },
    )
    usage.input += response.usage.input_tokens
    usage.output += response.usage.output_tokens
    output = (response.output_text or "").strip()
    if not output:
        raise LookupFailedError("empty response or refusal")
    try:
        answer = json.loads(output)
    except json.JSONDecodeError:
        raise LookupFailedError("response is not JSON") from None
    if not isinstance(answer, dict) or set(answer) != set(PHRASE_SCHEMA["required"]):
        raise LookupFailedError("response does not match the schema")
    is_idiom = answer["is_idiom"]
    phrase_fi = _clean(answer["phrase_fi"])
    translation_ru = _clean(answer["translation_ru"])
    if not isinstance(is_idiom, bool) or not translation_ru:
        raise LookupFailedError("response has an empty field")
    # A free combination's phrase_fi is the chapter's text (finish()); an
    # idiom's is the model's, so it must be there.
    if is_idiom and not phrase_fi:
        raise LookupFailedError("response has an empty field")
    return {
        "is_idiom": is_idiom,
        "phrase_fi": phrase_fi,
        "translation_ru": translation_ru,
        "words": _model_words(answer["words"]),
        "note_ru": _clean(answer["note_ru"]),
        "suggestion": _model_suggestion(answer["suggestion"]),
        "source_sentences": answer["source_sentences"],
    }


def _sentence_ru(target: PhraseTarget, numbers: object) -> tuple[str, bool]:
    """As reader.lookup._sentence_ru: the named sentences of the original,
    or the whole paragraph (True) when the numbers are unusable."""
    count = len(target.source_sentences)
    items = numbers if isinstance(numbers, list) else []
    chosen = sorted({n for n in items if _is_int(n)})
    if not chosen or any(not 0 <= n < count for n in chosen):
        return target.source_paragraph.strip(), True
    return " ".join(target.source_sentences[n] for n in chosen), False


# --- the server's check of the answer ------------------------------------------------


def _tags(reading: str) -> list[str]:
    """The tags of a reading's head (the last Cmp# component)."""
    return reading.split("Cmp#")[-1].split("+")[1:]


def _is_participle(reading: str) -> bool:
    """vilahdella+V+Act+PrsPrc+Pl+Ela, kiihottua+V+Act+PrfPrc+Sg+Gen,
    tehdä+V+Pss+PrfPrc+Sg+Par - a verb's participle (PrsPrc, PrfPrc,
    AgPrc, NegPrc)."""
    tags = _tags(reading)
    return "V" in tags and any(tag.endswith("Prc") for tag in tags)


@dataclass(frozen=True)
class _Readings:
    lemmas: list[str]
    # Verbs a participle reading of the word belongs to.
    participle_verbs: list[str]
    # Lemmas only the adjective twin of such a participle stands for
    # (juokseva+A beside juosta+V+...+PrsPrc): never taken over the verb.
    shadowed: set[str]

    @property
    def preferred(self) -> list[str]:
        """The lemmas to choose from when the model named none of them:
        the verb over its participle's adjective twin, and a common word
        over the names a capital adds ("Juokseva" is a place too)."""
        lemmas = [lemma for lemma in self.lemmas if lemma not in self.shadowed]
        common = [lemma for lemma in lemmas if not lemma[:1].isupper()]
        return common or lemmas


def _readings(surface: str) -> _Readings:
    readings = analyze(surface)
    if surface.lower() != surface:
        readings += [r for r in analyze(surface.lower()) if r not in readings]
    lemmas: list[str] = []
    verbs: list[str] = []
    by_lemma: dict[str, list[str]] = {}
    for reading in readings:
        lemma = reading_lemma(reading)
        if lemma not in lemmas:
            lemmas.append(lemma)
        by_lemma.setdefault(lemma, []).append(reading)
        if _is_participle(reading) and lemma not in verbs:
            verbs.append(lemma)
    shadowed = set()
    if verbs:
        shadowed = {
            lemma
            for lemma, own in by_lemma.items()
            if lemma not in verbs
            and any("A" in _tags(r) for r in own)
            and not any("V" in _tags(r) for r in own)
        }
    return _Readings(lemmas, verbs, shadowed)


def marked_lemmas(target: PhraseTarget) -> list[list[str]]:
    """fst_lemmas of each marked word, as the model is shown them (10.9):
    every lemma _word_lemma() would accept - the word's own and its
    lowercase's ("Kalle" gives kalle and Kalle). Calls the FST."""
    return [_readings(word).lemmas for word in target.words]


def _word_lemma(surface: str, model_lemma: str | None) -> tuple[str, bool]:
    """(lemma, flagged) for one marked word: the FST's lemma or the word
    itself, never a string only the model made up. `model_lemma` None - the
    model gave no entry for the word. flagged - the word goes to
    unknown_words: only a word the FST has no reading for (10.9)."""
    found = _readings(surface)
    if not found.lemmas:
        # A name or a rare word: shown as it is. "Moskova-joella" - the FST
        # knows the parts - is not flagged (fst_check.unknown_words' rule).
        return surface, bool(unknown_words(surface))
    if model_lemma is not None and model_lemma in found.lemmas:
        if model_lemma in found.shadowed and len(found.participle_verbs) == 1:
            return found.participle_verbs[0], False
        return model_lemma, False
    # The model named none of them: no guess - every FST lemma, "kuvi /
    # kuva", and the word is known, so no ⚠️.
    return " / ".join(found.preferred), False


def _match_words(target: PhraseTarget, model_words: list[dict]) -> list[dict | None]:
    """The model's entry for each marked word. Surfaces first (case
    ignored): the same place, then anywhere. Only then, when the model gave
    as many entries as there are words, the words still unmatched take the
    still unused entry at their own place - never an entry that names
    another marked word."""

    def norm(text: str) -> str:
        return " ".join(fst_words(text)).lower()

    surfaces = [norm(entry["surface"]) for entry in model_words]
    choice: list[int | None] = [None] * len(target.words)
    used: set[int] = set()
    for i, word in enumerate(target.words):
        if i < len(model_words) and surfaces[i] == word.lower():
            choice[i] = i
            used.add(i)
    for i, word in enumerate(target.words):
        if choice[i] is not None:
            continue
        for j, surface in enumerate(surfaces):
            if j not in used and surface == word.lower():
                choice[i] = j
                used.add(j)
                break
    if len(model_words) == len(target.words):
        for i in range(len(target.words)):
            if choice[i] is None and i not in used:
                choice[i] = i
                used.add(i)
    return [model_words[j] if j is not None else None for j in choice]


def _free_phrase(target: PhraseTarget, first_is_proper: bool) -> str:
    """A free combination as the chapter spells it. Its first word, when it
    opens the sentence with a capital, is lowercased - unless it is a name
    (10.9): the model marked it is_proper, or the FST knows it only
    capitalized (Helsinki, Liisa). A +Prop reading alone proves nothing:
    "Vanha" and "Mies" have one too (surnames), as "Kalle" has a lowercase
    one - the model tells them apart."""
    text = target.surface
    first = target.words[0] if target.words else ""
    if (
        target.start == target.sentence_first
        and first[:1].isupper()
        and text.startswith(first)
        and not first_is_proper
    ):
        lowered = first.lower()
        if lemmatize(lowered):
            return lowered + text[len(first) :]
    return text


def _suggestion(target: PhraseTarget, raw: object) -> dict | None:
    """The model's suggestion in paragraph word numbers, with its text from
    the chapter - or None when it does not stand."""
    if not isinstance(raw, dict):
        return None
    start, end = raw.get("start"), raw.get("end")
    phrase_ru = _clean(raw.get("phrase_ru"))
    if not (_is_int(start) and _is_int(end)) or not phrase_ru:
        return None
    if not 0 <= start <= end < len(target.sentence_words):
        return None
    if not MIN_WORDS <= end - start + 1 <= MAX_WORDS:
        return None
    first, last = target.sentence_first + start, target.sentence_first + end
    if (first, last) == (target.start, target.end):
        return None
    # 10.9: the selection widened, never another piece of the sentence.
    if not (first <= target.start and last >= target.end):
        return None
    a = word_span(target.sentence, start)
    b = word_span(target.sentence, end)
    if a is None or b is None:
        return None
    return {
        "start": first,
        "end": last,
        "surface": target.sentence[a[0] : b[1]],
        "phrase_ru": phrase_ru,
    }


def finish(target: PhraseTarget, result: dict) -> dict:
    """The cached answer made safe to show: phrase_fi, words, suggestion
    and unknown_words by the chapter's text and the FST. Calls the FST:
    run it off the event loop."""
    is_idiom = result["is_idiom"]
    entries = _match_words(target, result["words"])
    first_is_proper = bool(entries and entries[0] is not None and entries[0].get("is_proper"))
    phrase_fi = result["phrase_fi"] if is_idiom else _free_phrase(target, first_is_proper)
    flagged: list[str] = []
    words = []
    for surface, entry in zip(target.words, entries, strict=True):
        lemma, unknown = _word_lemma(surface, entry["lemma"] if entry is not None else None)
        if unknown:
            flagged.append(surface)
        words.append(
            {
                "surface": surface,
                "lemma": lemma,
                "form_ru": entry["form_ru"] if entry is not None else "",
                "translation_ru": entry["translation_ru"] if entry is not None else "",
            }
        )
    unknown = []
    for word in unknown_words(phrase_fi) + flagged:
        if word not in unknown:
            unknown.append(word)
    return {
        "phrase_fi": phrase_fi,
        "translation_ru": result["translation_ru"],
        "is_idiom": is_idiom,
        "sentence_ru": result["sentence_ru"],
        "words": words,
        "note_ru": _clean(result["note_ru"]),
        "suggestion": _suggestion(target, result["suggestion"]),
        "unknown_words": unknown,
    }


async def _explain(
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    target: PhraseTarget,
    usage: Usage,
    warmup: Warmup | None,
) -> dict:
    fst_lemmas = await asyncio.to_thread(marked_lemmas, target)
    try:
        answer = await _ask_model(client, breaker, model, target, usage, fst_lemmas)
    except CircuitOpenError:
        raise  # refused before any call went out
    except BaseException:
        if warmup is not None:
            warmup.touch()
        raise
    if warmup is not None:
        warmup.touch()
    sentence_ru, fallback = _sentence_ru(target, answer["source_sentences"])
    if fallback:
        logger.warning(
            "event=reader.phrase_source_fallback %s sentences=%d",
            target.ids,
            len(target.source_sentences),
        )
    # What the cache keeps: the model's answer, cleaned. finish() makes it
    # safe to show on every request.
    return {
        "is_idiom": answer["is_idiom"],
        "phrase_fi": answer["phrase_fi"],
        "translation_ru": answer["translation_ru"],
        "words": answer["words"],
        "note_ru": answer["note_ru"],
        "suggestion": answer["suggestion"],
        "sentence_ru": sentence_ru,
    }


async def phrase(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    locks: KeyedLocks,
    target: PhraseTarget,
    warmup: Warmup | None = None,
    *,
    usage: Usage | None = None,
) -> dict:
    """The /api/phrase answer for `target`, without in_deck (the app adds
    it), plus `cached`. Raises CircuitOpenError (and BudgetExceededError),
    LookupFailedError and OpenAI's errors. `usage` gets this call's tokens
    added (➕ logs them with its own)."""
    key = phrase_key(model, target)
    started = time.monotonic()
    tokens = Usage()
    flag = _book_text_in_flight.set(True)
    try:
        async with locks.hold(key):
            async with session_factory() as session:
                row = await session.get(LookupCache, key)
                cached = row.result if row is not None else None
            if cached is None:
                result = await _explain(client, breaker, model, target, tokens, warmup)
                await _store(session_factory, key, target.chapter_id, model, result)
            else:
                result = cached
        # The FST's calls - fresh every time: cheap, and never stale after
        # an FST update.
        shown = await asyncio.to_thread(finish, target, result)
    finally:
        _book_text_in_flight.reset(flag)
    if usage is not None:
        usage.input += tokens.input
        usage.output += tokens.output
    logger.info(
        "event=reader.phrase user_id=%s %s words=%d cached=%s input_tokens=%d output_tokens=%d "
        "is_idiom=%s unknown_words=%d breakdown=%d no_lemma=%d note=%s suggestion=%s "
        "duration_ms=%d",
        user_id_var.get(),
        target.ids,
        target.end - target.start + 1,
        cached is not None,
        tokens.input,
        tokens.output,
        shown["is_idiom"],
        len(shown["unknown_words"]),
        sum(1 for w in shown["words"] if w["form_ru"] or w["translation_ru"]),
        # The model's lemma was not the FST's: the FST's variants shown.
        sum(1 for w in shown["words"] if not w["lemma"] or " / " in w["lemma"]),
        "yes" if shown["note_ru"] else "no",
        "yes" if shown["suggestion"] is not None else "no",
        (time.monotonic() - started) * 1000,
    )
    return {
        "phrase_fi": shown["phrase_fi"],
        "surface": target.surface,
        "translation_ru": shown["translation_ru"],
        "is_idiom": shown["is_idiom"],
        "sentence_ru": shown["sentence_ru"],
        "unknown_words": shown["unknown_words"],
        "words": shown["words"],
        "note_ru": shown["note_ru"],
        "suggestion": shown["suggestion"],
        "cached": cached is not None,
    }


# --- ➕ ------------------------------------------------------------------------------


async def add_phrase_card(
    session_factory: async_sessionmaker[AsyncSession],
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    phrase_locks: KeyedLocks,
    card_locks: KeyedLocks,
    deck_locks: KeyedLocks,
    warmup: Warmup | None,
    user_id: int,
    chapter: BookChapter,
    book: Book,
    target: PhraseTarget,
) -> CardResult:
    """➕ of a phrase: the cached answer (or a fresh one, same breaker and
    errors as phrase()), saved as a kind="pattern" note in the chapter's
    deck. Raises what phrase() raises; a save that fails on its own is a
    CardResult with status failed."""
    started = time.monotonic()
    usage = Usage()
    flag = _book_text_in_flight.set(True)
    status = "error"
    try:
        key = f"phrase/{user_id}/{target.chapter_id}/{target.paragraph}/{target.start}/{target.end}"
        async with card_locks.hold(key):
            answer = await phrase(
                session_factory,
                client,
                breaker,
                model,
                phrase_locks,
                target,
                warmup,
                usage=usage,
            )
            candidate = {
                "kind": NoteKind.pattern.value,
                "lemma": answer["phrase_fi"],
                "translation_ru": answer["translation_ru"],
                "example_fi": target.sentence,
                "example_ru": answer["sentence_ru"],
                "meta": {
                    "surface": target.surface,
                    "phrase_span": list(target.span),
                    "is_idiom": answer["is_idiom"],
                    "words": answer["words"],
                    "note_ru": answer["note_ru"],
                },
            }

            async def save(deck_id: str, name: str, dedup: DedupState) -> CardResult:
                # A pattern has no part of speech: no lemma to settle, no
                # forms, no LLM call - the phrase string is the dedup key.
                outcome = await save_candidate(
                    session_factory,
                    client,
                    breaker,
                    model,
                    user_id,
                    deck_id,
                    candidate,
                    dedup,
                    datetime.now(UTC),
                    context=target.sentence,
                    origin=ORIGIN,
                )
                return CardResult(outcome.status, name, outcome.error)

            result = await save_in_chapter_deck(
                session_factory, deck_locks, user_id, chapter, book, save
            )
        status = result.status.value
        return result
    finally:
        _book_text_in_flight.reset(flag)
        logger.info(
            "event=reader.phrase_card user_id=%s %s status=%s input_tokens=%d output_tokens=%d "
            "duration_ms=%d",
            user_id_var.get(),
            target.ids,
            status,
            usage.input,
            usage.output,
            (time.monotonic() - started) * 1000,
        )
