"""The FST's side of saving a card candidate (plan 3.4): its lemma, part of
speech and forms, with the model only ever picking among what the FST
offers. Used by cards_save (the reader's ➕, the bot's ➕).

Up to three separate LLM calls, all structured (strict: true), each only
for a genuine ambiguity the FST can't settle alone:

1. resolve_note_forms() - plan 3.4: the FST (finn_cards.morphology) is the
   only thing allowed to produce a word form. When it resolves a form to
   several equally-weighted candidates ("ambiguous"), a second, separate LLM
   call picks the literary one - constrained by an enum built from exactly
   those FST candidates, so the schema itself makes it impossible for the
   model to return anything the FST didn't already generate.
2. choose_pos() - the same pattern one level up, for the part of speech
   itself. The FST says which parts of speech a lemma can have
   (morphology.pos_set_for_lemma); when the LLM's answer isn't one of them
   and there is more than one to choose from ("hakea" is both a verb and a
   noun), only the sentence can decide, so the LLM picks again from an enum
   of exactly the FST's set. See resolve_note_pos().
3. choose_lemma() - the same pattern for the lemma: when the LLM's lemma
   is not itself an FST lemma, the FST lemmatizes the word as the text
   spells it instead; when the text still leaves several (or the lemma is
   both a common word and a proper noun, "Kesä"), the LLM only picks among
   those FST lemmas. See resolve_note_lemma().
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime

from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from finn_cards.morphology import (
    FormsResult,
    forms_for_pos,
    generate_forms,
    lemmatize,
    pos_set_for_lemma,
)
from kielikaveri.db.models import Note
from kielikaveri.llm.breaker import CallBreaker

logger = logging.getLogger(__name__)

FORM_CHOICE_SCHEMA_NAME = "kielikaveri_form_choice"
POS_CHOICE_SCHEMA_NAME = "kielikaveri_pos_choice"
LEMMA_CHOICE_SCHEMA_NAME = "kielikaveri_lemma_choice"

# A candidate's field, never a note's: the word exactly as the text spells
# it. The FST lemmatizes it when the model's own lemma is made up
# (resolve_note_lemma); build_full_note() never copies it into the note.
SURFACE_FIELD = "surface_fi"


@dataclass
class TokenUsage:
    input_tokens: int
    output_tokens: int
    total_tokens: int


@dataclass
class ResolvedForms:
    principal_forms: dict[str, str]
    forms_source: str
    forms_verified: bool
    # The part of speech the forms were actually generated for - the LLM's
    # own answer when the FST confirmed it, the FST's when it corrected it
    # (see resolve_note_pos). Callers persist this, not the LLM's `pos`.
    pos: str | None = None


@dataclass
class ResolvedLemma:
    lemma: str
    # False: the FST knows neither the lemma nor the word as the text spells
    # it - saved anyway, but /add flags it for the student to check.
    in_dictionary: bool


class LLMNeededError(Exception):
    """The FST left a choice only the LLM can make (several parts of speech,
    several candidates for a form), and the caller passed no client - so
    nothing was decided. A caller without an OpenAI key passes client=None
    and gets its forms whenever the FST alone settles them."""


def _llm(client: AsyncOpenAI | None, op: str) -> AsyncOpenAI:
    if client is None:
        logger.info("event=llm.needed_no_client op=%s", op)
        raise LLMNeededError(op)
    return client


def _usage_from(response) -> TokenUsage:
    return TokenUsage(
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        total_tokens=response.usage.total_tokens,
    )


def _log_llm_request(op: str, model: str, **extra: object) -> None:
    """Every LLM call logs through here, never logger.debug() directly - the
    point is that op/model can't silently go missing at a future call site
    the way two hand-written logger calls eventually would (found while
    auditing: two ops already agreed by coincidence, not by anything
    enforcing it)."""
    suffix = "".join(f" {key}={value}" for key, value in extra.items())
    logger.debug("event=llm.request op=%s model=%s%s", op, model, suffix)


def _log_llm_response(
    op: str, model: str, duration_ms: int, usage: TokenUsage, **extra: object
) -> None:
    """Counterpart to _log_llm_request() - op/model/duration_ms/token counts
    are always present and always in this order; extra is only for fields
    specific to one op (e.g. lemma, needs_clarification)."""
    suffix = "".join(f" {key}={value}" for key, value in extra.items())
    logger.info(
        "event=llm.response op=%s model=%s duration_ms=%d input_tokens=%d output_tokens=%d "
        "total_tokens=%d%s",
        op,
        model,
        duration_ms,
        usage.input_tokens,
        usage.output_tokens,
        usage.total_tokens,
        suffix,
    )


async def resolve_ambiguous_forms(
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    lemma: str,
    pos: str,
    ambiguous: dict[str, list[str]],
    now: datetime,
) -> tuple[dict[str, str], TokenUsage]:
    """Have the LLM pick the literary form out of FST-generated candidates - never invent one."""
    breaker.check(now)
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": list(ambiguous.keys()),
        "properties": {
            name: {"type": "string", "enum": candidates} for name, candidates in ambiguous.items()
        },
    }
    _log_llm_request("resolve_ambiguous_forms", model, lemma=lemma)
    start = time.monotonic()
    response = await client.responses.create(
        model=model,
        instructions=(
            f"Лемма '{lemma}' ({pos}). Для каждой формы ниже несколько кандидатов "
            "от морфологического анализатора для одной и той же формы. Выбери "
            "литературный вариант, не архаичный и не разговорный. Схема ответа "
            "разрешает только значения из присланного списка."
        ),
        input=json.dumps(ambiguous, ensure_ascii=False),
        text={
            "format": {
                "type": "json_schema",
                "name": FORM_CHOICE_SCHEMA_NAME,
                "schema": schema,
                "strict": True,
            }
        },
    )
    duration_ms = int((time.monotonic() - start) * 1000)
    chosen = json.loads(response.output_text)
    usage = _usage_from(response)
    _log_llm_response("resolve_ambiguous_forms", model, duration_ms, usage, lemma=lemma)
    return chosen, usage


async def choose_pos(
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    lemma: str,
    allowed: list[str],
    context: str | None,
    now: datetime,
) -> tuple[str, TokenUsage]:
    """Have the LLM pick one part of speech out of the FST's own set - never invent one.

    Same shape as resolve_ambiguous_forms(): the enum is built from exactly
    what the FST allows, so the schema itself makes an answer outside that
    set impossible. The difference is what is being decided - which reading
    of the lemma the sentence actually uses, which is a question about
    meaning that the FST has never seen the material for.
    """
    breaker.check(now)
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["pos"],
        "properties": {"pos": {"type": "string", "enum": allowed}},
    }
    _log_llm_request("choose_pos", model, lemma=lemma)
    start = time.monotonic()
    response = await client.responses.create(
        model=model,
        instructions=(
            f"Лемма '{lemma}' по данным морфологического анализатора может быть "
            "несколькими частями речи - это разные слова, у которых совпало "
            "написание. Выбери ту часть речи, в которой слово употреблено в "
            "присланном предложении. Если предложения нет, выбери самое "
            "обычное для этой леммы значение. Схема ответа разрешает только "
            "значения из присланного списка."
        ),
        input=json.dumps(
            {"lemma": lemma, "allowed_pos": allowed, "example_fi": context or ""},
            ensure_ascii=False,
        ),
        text={
            "format": {
                "type": "json_schema",
                "name": POS_CHOICE_SCHEMA_NAME,
                "schema": schema,
                "strict": True,
            }
        },
    )
    duration_ms = int((time.monotonic() - start) * 1000)
    usage = _usage_from(response)
    _log_llm_response("choose_pos", model, duration_ms, usage, lemma=lemma)
    return json.loads(response.output_text)["pos"], usage


async def resolve_note_pos(
    client: AsyncOpenAI | None,
    breaker: CallBreaker,
    model: str,
    lemma: str,
    pos: str | None,
    context: str | None,
    now: datetime,
) -> tuple[str | None, TokenUsage | None]:
    """Reconcile the LLM's part of speech with the one(s) the FST allows for `lemma`.

    The invariant: the FST bounds the set of possible parts of speech, the
    LLM picks inside it. The FST is never allowed to *choose* - its readings
    all carry weight 0.0, so preferring one over another would be reading a
    ranking into an arbitrary order (plain `pos_set_for_lemma(lemma)` returns
    a set for exactly this reason).

    Four cases:

    * the FST knows nothing about `lemma` - keep the LLM's answer, nothing
      can confirm or refute it (unknown words must behave as before);
    * the LLM's answer is in the set - keep it;
    * the answer is outside the set and the set holds exactly one part of
      speech - take it. This is not guessing: there is nothing to choose
      between. "tuli" is the live case - the LLM sees "hän tuli kotiin" and
      answers "verbi", which belongs to the lemma "tulla", while the lemma
      "tuli" is only ever a noun;
    * the answer is outside the set and the set holds several - "hakea" is
      both a real verb and a real noun, and only the sentence says which -
      so ask the LLM again, constrained to the FST's set (choose_pos()).

    `client` None: only the last case needs it - it raises LLMNeededError.
    """
    if pos is None:
        return None, None

    allowed = pos_set_for_lemma(lemma)
    if not allowed:
        logger.debug("event=resolve_note_pos.unknown_lemma lemma=%s pos=%s", lemma, pos)
        return pos, None
    if pos in allowed:
        return pos, None

    if len(allowed) == 1:
        corrected = next(iter(allowed))
        logger.info(
            "event=resolve_note_pos.corrected lemma=%s llm_pos=%s pos=%s",
            lemma,
            pos,
            corrected,
        )
        return corrected, None

    logger.debug(
        "event=resolve_note_pos.ambiguous lemma=%s llm_pos=%s allowed=%s",
        lemma,
        pos,
        ",".join(sorted(allowed)),
    )
    chosen, usage = await choose_pos(
        _llm(client, "choose_pos"), breaker, model, lemma, sorted(allowed), context, now
    )
    if chosen not in allowed:
        # The strict enum should make this unreachable; if it ever happens,
        # fall back to the LLM's original answer rather than to an arbitrary
        # member of the set - generate_forms() then simply finds no forms and
        # the note degrades to forms_verified=False, which is honest.
        logger.warning(
            "event=resolve_note_pos.invalid_choice lemma=%s pos=%s chosen=%s",
            lemma,
            pos,
            chosen,
        )
        return pos, usage
    logger.info(
        "event=resolve_note_pos.chosen lemma=%s llm_pos=%s pos=%s allowed=%s",
        lemma,
        pos,
        chosen,
        ",".join(sorted(allowed)),
    )
    return chosen, usage


def _add_usage(first: TokenUsage | None, second: TokenUsage | None) -> TokenUsage | None:
    """One note can now cost two tie-break calls (pos, then forms) - report both."""
    if first is None:
        return second
    if second is None:
        return first
    return TokenUsage(
        input_tokens=first.input_tokens + second.input_tokens,
        output_tokens=first.output_tokens + second.output_tokens,
        total_tokens=first.total_tokens + second.total_tokens,
    )


async def resolve_note_forms(
    client: AsyncOpenAI | None,
    breaker: CallBreaker,
    model: str,
    lemma: str,
    pos: str | None,
    now: datetime,
    context: str | None = None,
) -> tuple[ResolvedForms, TokenUsage | None]:
    """FST first (finn_cards.morphology); LLM only breaks ties among real FST forms.

    `pos` arrives from the LLM and is checked against the FST before it is
    used - resolve_note_pos() does that, and this is the single production
    path into generate_forms(), so no caller can bypass the check. The part
    of speech the forms were really generated for comes back on
    ResolvedForms.pos; persist that one. `context` is the note's Finnish
    example sentence, needed only for a lemma the FST allows in several
    parts of speech.

    generate_forms()/forms_for_pos() only have a principal-forms table for
    verbi/substantiivi/adjektiivi and raise ValueError on anything else -
    including pos=None. The LLM's strict schema can still hand us either:
    note.pos allows all 11 cards/schema.json parts of speech, and the
    kind=word -> pos required rule lives in schema.json's `allOf`, which
    strict_schema._make_strict() drops (no strict-mode equivalent), so pos
    is nullable there regardless of kind. Treat both as "FST has nothing"
    rather than letting the ValueError crash the /add confirmation handler.

    `client` None: the forms come from the FST alone when it settles them
    (one part of speech, no form with several candidates); a choice the LLM
    would make raises LLMNeededError instead, nothing decided. /add always
    passes its client and behaves as it always did.
    """
    pos, usage = await resolve_note_pos(client, breaker, model, lemma, pos, context, now)
    try:
        result: FormsResult = generate_forms(lemma, pos)
    except ValueError:
        # Always forms_verified=False - a real degradation (unverified LLM
        # guess stands in for the FST), not a routine branch.
        logger.warning(
            "event=resolve_note_forms.fallback reason=no_fst_table lemma=%s pos=%s "
            "forms_source=llm",
            lemma,
            pos,
        )
        return ResolvedForms({}, "llm", False, pos), usage
    covered = result.principal_forms.keys() | result.ambiguous.keys()
    missing = set(forms_for_pos(pos)) - covered

    forms = dict(result.principal_forms)
    rejected: dict[str, object] = {}
    if result.ambiguous:
        # Routine, not a degradation: the FST did resolve every form, it just
        # returned several equally-weighted candidates for some of them - the
        # follow-up LLM call still only picks among real FST output.
        logger.debug(
            "event=resolve_note_forms.ambiguous lemma=%s pos=%s forms=%s",
            lemma,
            pos,
            list(result.ambiguous),
        )
        chosen, forms_usage = await resolve_ambiguous_forms(
            _llm(client, "resolve_ambiguous_forms"),
            breaker,
            model,
            lemma,
            pos,
            result.ambiguous,
            now,
        )
        usage = _add_usage(usage, forms_usage)
        # The strict enum should make an answer outside the FST candidates
        # unreachable; if it ever happens, don't persist it - only the
        # ambiguous forms are read, and a bad one degrades the note.
        for name, candidates in result.ambiguous.items():
            value = chosen.get(name)
            if value in candidates:
                forms[name] = value
            else:
                rejected[name] = value

    if missing:
        forms_source, forms_verified = "llm", False
        logger.warning(
            "event=resolve_note_forms.fallback reason=fst_missing lemma=%s pos=%s missing=%s",
            lemma,
            pos,
            sorted(missing),
        )
    elif rejected:
        forms_source, forms_verified = "llm", False
        logger.warning(
            "event=resolve_note_forms.fallback reason=invalid_choice lemma=%s pos=%s "
            "rejected=%s chosen=%s",
            lemma,
            pos,
            ",".join(rejected),
            ",".join(str(value) for value in rejected.values()),
        )
    elif result.ambiguous:
        forms_source, forms_verified = "fst+llm", True
    else:
        forms_source, forms_verified = "fst", True

    logger.debug(
        "event=resolve_note_forms.decision lemma=%s pos=%s forms_source=%s forms_verified=%s",
        lemma,
        pos,
        forms_source,
        forms_verified,
    )
    return ResolvedForms(forms, forms_source, forms_verified, pos), usage


async def choose_lemma(
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    surface: str,
    allowed: list[str],
    context: str | None,
    now: datetime,
) -> tuple[str, TokenUsage]:
    """Have the LLM pick which FST lemma `surface` is a form of - never invent one.

    Same shape as choose_pos(): the enum is exactly lemmatize(surface), so
    the schema itself rules out a lemma the FST never produced.
    """
    breaker.check(now)
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["lemma"],
        "properties": {"lemma": {"type": "string", "enum": allowed}},
    }
    _log_llm_request("choose_lemma", model, surface=surface)
    start = time.monotonic()
    response = await client.responses.create(
        model=model,
        instructions=(
            f"Слово '{surface}' по данным морфологического анализатора может быть "
            "формой нескольких разных лемм. Выбери лемму, формой которой слово "
            "является в присланном предложении. Если предложения нет, выбери самую "
            "обычную. Схема ответа разрешает только значения из присланного списка."
        ),
        input=json.dumps(
            {"surface": surface, "allowed_lemmas": allowed, "example_fi": context or ""},
            ensure_ascii=False,
        ),
        text={
            "format": {
                "type": "json_schema",
                "name": LEMMA_CHOICE_SCHEMA_NAME,
                "schema": schema,
                "strict": True,
            }
        },
    )
    duration_ms = int((time.monotonic() - start) * 1000)
    usage = _usage_from(response)
    _log_llm_response("choose_lemma", model, duration_ms, usage, surface=surface)
    return json.loads(response.output_text)["lemma"], usage


async def resolve_note_lemma(
    client: AsyncOpenAI,
    breaker: CallBreaker,
    model: str,
    lemma: str,
    pos: str | None,
    surface: str | None,
    context: str | None,
    now: datetime,
) -> tuple[ResolvedLemma, TokenUsage | None]:
    """The lemma a candidate is saved under - the FST's, whenever it has one.

    The LLM sometimes makes a lemma up ("riensiä" for the text's "riensi",
    whose real lemma is "rientää"), answers with an inflected form, or with
    the lemma of another word spelled like the text's form ("tuli" the noun
    for "Hän tuli kotiin.", whose verb is tulla). The FST can't analyze a
    made-up string, but it can analyze the word as the text spells it
    (`surface`, see _chat_schema()). The options are always FST lemmas:

    * `lemma` itself, up to case and in the FST's spelling ("Seurojentalo"
      -> seurojentalo) - if it is a lemma of `surface` too and of the LLM's
      `pos` (it describes the same reading in the same sentence). Usually
      one; a capitalized word can also be a proper noun, though ("Kesä" ->
      kesä, Kesä - a lowercase surface gets no proper noun reading, so
      "kesällä" leaves just kesä);
    * otherwise lemmatize(surface) - or lemmatize(lemma), with no `surface`
      (candidates cached before the field existed) or one the FST can't
      analyze - narrowed to `pos`. "tuli" + verbi gives tulla, "Usko" +
      verbi gives uskoa, never the FST's first lemma or a wrong-pos one;
    * no reading of `pos` at all - the pos is what's wrong: `lemma` if the
      FST has it (resolve_note_pos() fixes the pos), else all of them;
    * `surface` capitalized mid-sentence (_capitalized_mid_sentence) - its
      proper noun lemmas of `pos`, if any: Finnish capitalizes nothing else
      there. A sentence-initial capital says nothing: "Kesä on lyhyt." is
      summer, "Turku on kaunis." is the city;
    * one left - take it, otherwise the LLM picks from an enum of them
      (choose_lemma()).

    No options at all - keep `lemma` as is, but flagged: it may be a real
    word the FST lacks (slang, a loan, a rare word), so it can't simply be
    rejected.
    """
    if pos is None:
        # kind="pattern" - a construction, not a lemma (see canonical_key).
        return ResolvedLemma(lemma, in_dictionary=True), None

    lemma_options = lemmatize(lemma)
    surface_options = lemmatize(surface) if surface else []
    if not lemma_options and not surface_options:
        logger.info("event=resolve_note_lemma.unknown lemma=%s surface=%s", lemma, surface)
        return ResolvedLemma(lemma, in_dictionary=False), None

    case_matches = _case_matches(lemma, lemma_options)
    if surface_options:
        case_matches = [option for option in case_matches if option in surface_options]
    options = _of_pos(case_matches, pos)
    if not options:
        # `lemma` is not a lemma of this reading: made up, inflected, or the
        # lemma of another word that shares the spelling ("tuli" the noun for
        # the verb form "tuli" of tulla). The text's word decides.
        candidates = surface_options or lemma_options
        options = _of_pos(candidates, pos)
        # No reading of that part of speech at all - the LLM's pos is what's
        # wrong, not its lemma (resolve_note_pos() corrects it later). Keep
        # its lemma if the FST has one, otherwise every candidate - never a
        # wrong-pos subset that leaves the right lemma out of the enum.
        options = options or case_matches or candidates

    usage = None
    if _capitalized_mid_sentence(surface, context):
        # The capitalized options already found first ("Helsinki" for
        # "Asun Helsingissä." stays the answer, not one of the surface's
        # junk splits like Helsing); the surface's only for a lowercase LLM
        # lemma ("lahti" -> Lahti).
        proper = [o for o in options if o[:1].isupper()] or _of_pos(
            [o for o in surface_options if o[:1].isupper()], pos
        )
        options = proper or options
    if len(options) == 1:
        chosen = options[0]
    else:
        chosen, usage = await choose_lemma(
            client, breaker, model, surface or lemma, sorted(options), context, now
        )
        if chosen not in options:
            # The strict enum should make this unreachable - keep the LLM's
            # lemma rather than an arbitrary option, and flag it honestly.
            logger.warning(
                "event=resolve_note_lemma.invalid_choice lemma=%s surface=%s chosen=%s",
                lemma,
                surface,
                chosen,
            )
            return ResolvedLemma(lemma, in_dictionary=False), usage

    if chosen != lemma:
        logger.info(
            "event=resolve_note_lemma.corrected llm_lemma=%s surface=%s lemma=%s",
            lemma,
            surface,
            chosen,
        )
    return ResolvedLemma(chosen, in_dictionary=True), usage


# What may stand right before a capital for it to count as mid-sentence
# (besides a letter or a digit): anything else - a newline, a quote, a
# bracket, a dash, a list marker, an emoji, ":" before direct speech - may
# just as well start a sentence, a heading or a list item.
_MID_SENTENCE_BEFORE = ",;"
_SENTENCE_END = ".!?…"


def _of_pos(lemmas: list[str], pos: str) -> list[str]:
    """The lemmas the FST allows `pos` for - or, only if there are none, those
    it names no part of speech for at all (it can't say, so can't rule out).
    """
    allowed = {lemma: pos_set_for_lemma(lemma) for lemma in lemmas}
    return [lemma for lemma in lemmas if pos in allowed[lemma]] or [
        lemma for lemma in lemmas if not allowed[lemma]
    ]


def _case_matches(word: str, lemmas: list[str]) -> list[str]:
    """The lemmas among `lemmas` that are `word` up to case, in the FST's spelling.

    The FST analyzes a capitalized common word fine ("Seurojentalo" ->
    seuratalo, seurojentalo, Seura), so this is a plain comparison against
    its lemmas - `word` is never lowercased before lemmatize(): the FST
    gives no proper noun readings for a lowercase string ("helsinki" ->
    nothing). A capitalized `word` can match twice, the common word and a
    proper noun ("Kesä" -> kesä, Kesä); a lowercase one at most once.
    """
    folded = word.casefold()
    return [lemma for lemma in lemmas if lemma.casefold() == folded]


def _capitalized_mid_sentence(surface: str | None, context: str | None) -> bool:
    """Whether the text capitalizes `surface` where only a proper noun would be.

    Errs towards False ("don't know" - the caller then asks the LLM),
    because True skips that call and a wrong True saves the proper noun
    instead of the common word - a silent duplicate of an existing card.
    So an occurrence spelled exactly like `surface` counts only when, on
    its own line, a letter, a digit, "," or ";" comes right before it
    (spaces aside), and a sentence-ending mark comes after it - a line with
    none is a heading or a list item, where Title Case is common.
    """
    if not surface or not context or not surface[:1].isupper():
        return False
    for match in re.finditer(rf"(?<!\w){re.escape(surface)}(?!\w)", context):
        line_start = context.rfind("\n", 0, match.start()) + 1
        line_end = context.find("\n", match.end())
        before = context[line_start : match.start()].rstrip(" \t")
        after = context[match.end() : len(context) if line_end == -1 else line_end]
        if (
            before
            and (before[-1].isalnum() or before[-1] in _MID_SENTENCE_BEFORE)
            and any(mark in after for mark in _SENTENCE_END)
        ):
            return True
    return False


def _dictionary_lemma(word: str, pos: str) -> str | None:
    """The FST's lemma for `word`, spelled the FST's way - or None if it can't analyze it.

    No context here (see canonical_key()), so in order:

    * `word` is itself a lemma, same case - `word` ("Helsinki", "hakea",
      and "Kesä" the proper noun as much as "kesä");
    * it is a lemma up to case - the FST's spelling of it. `word in lemmas`
      alone missed the case-shifted match and fell through to lemmas[0] -
      a *different* word ("Seurojentalo" -> seuratalo): the duplicate
      `seurojentalo` pair found in production 11.09.2026. Several such
      matches - the first in the FST's (deterministic) reading order; not
      seen in practice, see _case_matches();
    * otherwise `word` is an inflected form - the first lemma it inflects
      whose part of speech is `pos`, or the first one at all if none is
      ("Töitä" -> työ, "Helsingissä" -> Helsinki, "tulin" as a noun -> tuli,
      not the verb tulla).
    """
    lemmas = lemmatize(word)
    if word in lemmas:
        return word
    case_matches = _case_matches(word, lemmas)
    if case_matches:
        return case_matches[0]
    lemmas = [lemma for lemma in lemmas if pos in pos_set_for_lemma(lemma)] or lemmas
    return lemmas[0] if lemmas else None


def canonical_key(lemma: str, pos: str | None) -> tuple[str, str | None]:
    """Dedup key (plan phase 3): lemmatize a typed lemma, don't trust it as a lemma.

    `cards/instructions.md`: the LLM sometimes returns an inflected form as
    "lemma" (e.g. töitä instead of työ) - lemmatize() resolves that. `pos` is
    part of the key so homonyms with different parts of speech stay distinct
    (kuusi the noun "spruce" vs kuusi the numeral "six" - pos_set_for_lemma()
    is what says which of the two a note means). kind="pattern" has no real
    lemma to resolve - pos is None there, so the raw construction string is
    the key as-is.

    Context-free, for /edit, where the student types the lemma: a capital
    they typed is taken as meant ("Kesä" stays the proper noun). /add has
    the text's sentence and settles the lemma in resolve_note_lemma()
    instead; whatever lemma it chooses is stable here
    (canonical_key(chosen) keeps `chosen`), being an exact FST lemma.

    Only the lemma is settled here. The part of speech is passed through
    untouched and reconciled with the FST later, in resolve_note_pos().
    """
    if pos is None:
        return lemma, None
    return _dictionary_lemma(lemma, pos) or lemma, pos


async def existing_note_keys(
    session: AsyncSession, user_id: int, deck_id: str | None = None
) -> set[tuple[str, str | None]]:
    """Dedup universe for one /add batch.

    Scoped to `deck_id` when given (plan: per-deck dedup, requested
    03.09.2026 - a word already in one deck should still be addable to
    another; the same word shouldn't live twice in the *same* deck).
    `deck_id=None` keeps the old global-per-user behaviour for callers that
    don't yet know which deck (there are none left in bot/add.py, but the
    parameter is optional rather than required so this isn't a breaking
    change for any other future caller).
    """
    stmt = select(Note.lemma, Note.pos).where(Note.user_id == user_id)
    if deck_id is not None:
        stmt = stmt.where(Note.deck_id == deck_id)
    rows = (await session.execute(stmt)).all()
    return {(lemma, pos) for lemma, pos in rows}


def _drop_nulls(value):
    """Recursively drop dict keys whose value is None.

    Strict-mode structured outputs can only express "optional" as a
    ["type", "null"] union (see strict_schema.py) - every optional field the
    LLM skipped (pos on a pattern candidate, rektio, puhekieli, ...)
    comes back explicitly `null` rather than omitted. cards/schema.json
    itself doesn't allow null on most of those fields, only omission, so the
    two need reconciling before the result can validate against it.
    """
    if isinstance(value, dict):
        return {k: _drop_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_nulls(v) for v in value]
    return value


def build_full_note(
    candidate: dict,
    resolved: ResolvedForms | None,
    origin: str = "text",
) -> dict:
    """Fill in the fields our own code owns: id, the forms (the FST's) and
    origin - "text" for a word's ➕ (the reader, the bot), "reader_phrase"
    for a phrase (reader/phrase.py)."""
    candidate = _drop_nulls(candidate)
    meta = candidate.get("meta", {})
    meta["origin"] = origin
    if resolved is not None:
        meta["principal_forms"] = resolved.principal_forms
        meta["forms_source"] = resolved.forms_source
        meta["forms_verified"] = resolved.forms_verified
    else:
        meta["principal_forms"] = {}
        meta["forms_source"] = "llm"
        meta["forms_verified"] = False

    note = {
        "id": str(uuid.uuid4()),
        "lemma": candidate["lemma"],
        "translation_ru": candidate["translation_ru"],
        "example_fi": candidate["example_fi"],
        "example_ru": candidate["example_ru"],
        "kind": candidate["kind"],
        "meta": meta,
    }
    if "pos" in candidate:
        note["pos"] = candidate["pos"]
    return note
