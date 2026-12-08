import json
import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from conftest import log_fields

from kielikaveri.db.models import Deck, Note, NoteKind
from kielikaveri.ingest import (
    LLMNeededError,
    ResolvedLemma,
    TokenUsage,
    _capitalized_mid_sentence,
    _log_llm_request,
    _log_llm_response,
    _of_pos,
    build_full_note,
    canonical_key,
    choose_pos,
    existing_note_keys,
    resolve_ambiguous_forms,
    resolve_note_forms,
    resolve_note_lemma,
    resolve_note_pos,
)
from kielikaveri.llm.breaker import CallBreaker, CircuitOpenError

NOW = datetime(2026, 8, 25, 10, 0, tzinfo=UTC)


def make_breaker() -> CallBreaker:
    return CallBreaker(max_calls=60, window=timedelta(minutes=10))


def fake_response(payload: dict, input_tokens=10, output_tokens=5) -> SimpleNamespace:
    return SimpleNamespace(
        output_text=json.dumps(payload, ensure_ascii=False),
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        ),
    )


# --- canonical_key -------------------------------------------------


def test_canonical_key_lemmatizes_an_inflected_form_by_its_pos():
    # "tulin" is a form of both tulla (verb) and tuli (noun) - the FST lists
    # tulla first, which is only right for a verb.
    assert canonical_key("tulin", "substantiivi") == ("tuli", "substantiivi")
    assert canonical_key("tulin", "verbi") == ("tulla", "verbi")
    # A capital the FST's lemma lacks: the lemma as the FST spells it.
    assert canonical_key("Kirjasto", "substantiivi") == ("kirjasto", "substantiivi")


def test_canonical_key_leaves_a_word_the_fst_does_not_know_unchanged():
    assert canonical_key("Xyzquu", "substantiivi") == ("Xyzquu", "substantiivi")


# --- strict schema wrapper -------------------------------------------------------


async def test_resolve_note_forms_skips_the_llm_when_fst_is_unambiguous():
    client = MagicMock()
    client.responses.create = AsyncMock()
    breaker = make_breaker()

    resolved, usage = await resolve_note_forms(
        client, breaker, "gpt-5.6-terra", "hakea", "verbi", NOW
    )

    assert resolved.forms_source == "fst"
    assert resolved.forms_verified is True
    assert resolved.principal_forms["preesens_1s"] == "haen"
    assert usage is None
    client.responses.create.assert_not_called()


async def test_resolve_note_forms_asks_the_llm_only_for_the_ambiguous_form():
    client = MagicMock()
    client.responses.create = AsyncMock(
        return_value=fake_response({"monikon_genetiivi": "hampaiden"})
    )
    breaker = make_breaker()

    resolved, usage = await resolve_note_forms(
        client, breaker, "gpt-5.6-terra", "hammas", "substantiivi", NOW
    )

    assert resolved.forms_source == "fst+llm"
    assert resolved.forms_verified is True
    assert resolved.principal_forms["monikon_genetiivi"] == "hampaiden"
    assert (
        resolved.principal_forms["genetiivi"] == "hampaan"
    )  # untouched FST form survives the merge
    assert usage is not None
    client.responses.create.assert_called_once()


async def test_resolve_note_forms_without_a_client_settles_what_the_fst_settles():
    # The reader's lemma edit with no OpenAI key (plan П8, 8.5.2).
    resolved, usage = await resolve_note_forms(
        None, make_breaker(), "gpt-5.6-terra", "hakea", "verbi", NOW
    )

    assert (resolved.forms_source, resolved.forms_verified) == ("fst", True)
    assert resolved.principal_forms["preesens_1s"] == "haen"
    assert usage is None


@pytest.mark.parametrize(
    ("lemma", "pos"),
    [
        ("hammas", "substantiivi"),  # several plural genitives
        ("hakea", "adverbi"),  # verb or noun - only the sentence says
    ],
)
async def test_resolve_note_forms_without_a_client_refuses_a_choice(lemma, pos):
    breaker = CallBreaker(max_calls=1, window=timedelta(minutes=10))

    with pytest.raises(LLMNeededError):
        await resolve_note_forms(None, breaker, "gpt-5.6-terra", lemma, pos, NOW)

    # Nothing was spent: the breaker still allows its one call.
    breaker.check(NOW)


@pytest.mark.parametrize(
    "llm_payload",
    [
        # A value outside the FST enum ("hammasten" is not an FST candidate).
        {"monikon_genetiivi": "hammasten"},
        # The ambiguous form is not answered at all.
        {},
    ],
)
async def test_resolve_note_forms_rejects_an_llm_choice_outside_the_fst_candidates(llm_payload):
    # Regression, production bug: the strict enum is the only guard on the
    # LLM's answer, and whatever came back was merged as forms_verified=True.
    # The FST is real here - only the OpenAI response is faked.
    client = MagicMock()
    client.responses.create = AsyncMock(return_value=fake_response(llm_payload))

    resolved, usage = await resolve_note_forms(
        client, make_breaker(), "gpt-5.6-terra", "hammas", "substantiivi", NOW
    )

    client.responses.create.assert_called_once()
    schema = client.responses.create.call_args.kwargs["text"]["format"]["schema"]
    assert schema["properties"]["monikon_genetiivi"]["enum"] == ["hampaitten", "hampaiden"]
    assert resolved.forms_verified is False
    assert resolved.forms_source == "llm"
    assert resolved.principal_forms["genetiivi"] == "hampaan"
    assert "monikon_genetiivi" not in resolved.principal_forms
    assert usage is not None


async def test_resolve_note_forms_ignores_an_llm_key_it_was_not_asked_about():
    # Only the ambiguous forms are the LLM's to answer - an extra key must not
    # overwrite an unambiguous FST form.
    client = MagicMock()
    client.responses.create = AsyncMock(
        return_value=fake_response({"monikon_genetiivi": "hampaiden", "genetiivi": "hammaksen"})
    )

    resolved, _usage = await resolve_note_forms(
        client, make_breaker(), "gpt-5.6-terra", "hammas", "substantiivi", NOW
    )

    assert resolved.principal_forms["genetiivi"] == "hampaan"
    assert resolved.principal_forms["monikon_genetiivi"] == "hampaiden"
    assert "hammaksen" not in resolved.principal_forms.values()
    assert resolved.forms_source == "fst+llm"
    assert resolved.forms_verified is True


async def test_resolve_note_forms_handles_a_pos_with_no_forms_table():
    # adverbi is a valid note.pos (cards/schema.json), but forms_for_pos()
    # only covers verbi/substantiivi/adjektiivi - must degrade, not crash.
    client = MagicMock()
    client.responses.create = AsyncMock()
    breaker = make_breaker()

    resolved, usage = await resolve_note_forms(
        client, breaker, "gpt-5.6-terra", "kuitenkin", "adverbi", NOW
    )

    assert resolved.forms_source == "llm"
    assert resolved.forms_verified is False
    assert resolved.principal_forms == {}
    assert usage is None
    client.responses.create.assert_not_called()


# --- resolve_note_pos -------------------------------------------------------------
#
# Integration-level on the morphology side on purpose: the FST is the real
# one, only the OpenAI client is faked. The whole bug class these cover is
# the LLM naming a part of speech that belongs to a *different* lemma which
# merely spells the same, so a mocked pos_set_for_lemma() would test nothing.


async def test_resolve_note_pos_keeps_a_pos_the_fst_confirms():
    client = MagicMock()
    client.responses.create = AsyncMock()

    pos, usage = await resolve_note_pos(
        client, make_breaker(), "gpt-5.6-terra", "kissa", "substantiivi", "Kissa nukkuu.", NOW
    )

    assert pos == "substantiivi"
    assert usage is None
    client.responses.create.assert_not_called()


async def test_resolve_note_pos_corrects_when_the_lemma_allows_exactly_one():
    # The live bug: "hän tuli kotiin" makes the LLM answer verbi, which is
    # right about the sentence and wrong about the lemma - "tuli" the lemma
    # is only ever the noun "fire". One allowed pos means there is nothing
    # to choose between, so no second LLM call.
    client = MagicMock()
    client.responses.create = AsyncMock()

    pos, usage = await resolve_note_pos(
        client, make_breaker(), "gpt-5.6-terra", "tuli", "verbi", "Hän tuli kotiin.", NOW
    )

    assert pos == "substantiivi"
    assert usage is None
    client.responses.create.assert_not_called()


async def test_resolve_note_pos_keeps_the_llm_pos_for_a_lemma_the_fst_does_not_know():
    # Unknown words must behave exactly as before: the FST can neither
    # confirm nor refute, so nothing is corrected and nothing is asked.
    client = MagicMock()
    client.responses.create = AsyncMock()

    pos, usage = await resolve_note_pos(
        client, make_breaker(), "gpt-5.6-terra", "xyzquu", "substantiivi", "Xyzquu on täällä.", NOW
    )

    assert pos == "substantiivi"
    assert usage is None
    client.responses.create.assert_not_called()


async def test_resolve_note_pos_never_picks_the_first_of_several_allowed():
    # "hakea" really is both a verb and a noun under one lemma. The FST has
    # no ranking to offer (both readings weigh 0.0), so the code must ask
    # rather than take whichever came out of the analyzer first.
    client = MagicMock()
    client.responses.create = AsyncMock(return_value=fake_response({"pos": "verbi"}))

    pos, usage = await resolve_note_pos(
        client, make_breaker(), "gpt-5.6-terra", "hakea", "adjektiivi", "Haen töitä.", NOW
    )

    client.responses.create.assert_called_once()
    assert pos == "verbi"
    assert usage is not None


async def test_resolve_note_pos_asks_the_llm_with_an_enum_built_from_the_fst():
    client = MagicMock()
    client.responses.create = AsyncMock(return_value=fake_response({"pos": "substantiivi"}))

    pos, _usage = await resolve_note_pos(
        client, make_breaker(), "gpt-5.6-terra", "hakea", "adjektiivi", "Hakea oli pitkä.", NOW
    )

    kwargs = client.responses.create.call_args.kwargs
    schema = kwargs["text"]["format"]["schema"]
    # sorted() of the FST set, so the enum can't smuggle in an order that
    # means something - and "adjektiivi", the LLM's own first answer, is not
    # among the options precisely because the FST ruled it out.
    assert schema["properties"]["pos"]["enum"] == ["substantiivi", "verbi"]
    assert kwargs["text"]["format"]["strict"] is True
    assert "Hakea oli pitkä." in kwargs["input"]
    assert pos == "substantiivi"


async def test_resolve_note_pos_rejects_a_choice_outside_the_fst_set():
    # The strict enum should make this impossible; if it ever happens we keep
    # the LLM's original answer rather than inventing a pick of our own.
    client = MagicMock()
    client.responses.create = AsyncMock(return_value=fake_response({"pos": "adverbi"}))

    pos, _usage = await resolve_note_pos(
        client, make_breaker(), "gpt-5.6-terra", "hakea", "adjektiivi", "Haen töitä.", NOW
    )

    assert pos == "adjektiivi"


async def test_resolve_note_pos_leaves_a_missing_pos_alone():
    # kind="pattern" and the strict-schema nullable pos (see
    # resolve_note_forms' docstring) both arrive as None - nothing to check.
    client = MagicMock()
    client.responses.create = AsyncMock()

    pos, usage = await resolve_note_pos(
        client, make_breaker(), "gpt-5.6-terra", "hakea", None, None, NOW
    )

    assert pos is None
    assert usage is None
    client.responses.create.assert_not_called()


async def test_resolve_note_pos_does_not_borrow_voida_readings_for_voi():
    # "voi" as a lemma is the noun/particle/interjection; the five verb
    # readings all belong to "voida". So verbi is not an option here, and
    # because three options remain the choice goes back to the LLM.
    client = MagicMock()
    client.responses.create = AsyncMock(return_value=fake_response({"pos": "substantiivi"}))

    pos, _usage = await resolve_note_pos(
        client, make_breaker(), "gpt-5.6-terra", "voi", "verbi", "Ostin voita.", NOW
    )

    enum = client.responses.create.call_args.kwargs["text"]["format"]["schema"]["properties"][
        "pos"
    ]["enum"]
    assert "verbi" not in enum
    assert enum == ["interjektio", "partikkeli", "substantiivi"]
    assert pos == "substantiivi"


async def test_resolve_note_pos_does_not_use_another_lemmas_reading_for_kuusi():
    # "kuu+N+Sg+Nom+PxSg2" ("your moon") spells "kuusi" too. It must not
    # widen the lemma "kuusi"'s own set, which is noun + numeral.
    client = MagicMock()
    client.responses.create = AsyncMock(return_value=fake_response({"pos": "numeraali"}))

    pos, _usage = await resolve_note_pos(
        client, make_breaker(), "gpt-5.6-terra", "kuusi", "verbi", "Minulla on kuusi kirjaa.", NOW
    )

    enum = client.responses.create.call_args.kwargs["text"]["format"]["schema"]["properties"][
        "pos"
    ]["enum"]
    assert enum == ["numeraali", "substantiivi"]
    assert pos == "numeraali"


async def test_resolve_note_pos_does_not_fall_back_to_a_pick_when_the_breaker_is_open():
    # The important half of "never take the first pos": when the tie-break
    # call cannot happen at all, the answer is an honest failure, not a
    # quietly chosen member of the set. /add reports the word as failed.
    client = MagicMock()
    client.responses.create = AsyncMock()
    breaker = CallBreaker(max_calls=0, window=timedelta(minutes=10))

    with pytest.raises(CircuitOpenError):
        await resolve_note_pos(
            client, breaker, "gpt-5.6-terra", "hakea", "adjektiivi", "Haen töitä.", NOW
        )

    client.responses.create.assert_not_called()


# --- resolve_note_lemma: lemma from the surface form -----------------------------
# Real FST, only the OpenAI client is faked - see the resolve_note_pos section.


@pytest.mark.parametrize(
    ("lemma", "pos", "surface", "context", "expected"),
    [
        # The live case: the LLM read "riensi" and answered "riensiä", which
        # is not a Finnish word. The FST can't analyze that, but it can
        # analyze "riensi" - one lemma, so nothing to ask.
        ("riensiä", "verbi", "riensi", "Hän riensi.", "rientää"),
        ("hakea", "verbi", "haen", "Haen töitä.", "hakea"),
        # canonical_key()'s behaviour is kept: "töitä" is a form the FST knows.
        ("töitä", "substantiivi", None, None, "työ"),
        # A sentence-initial word the LLM copied with its capital: the FST's
        # own (lowercase) spelling of that very lemma, not the first lemma on
        # its list.
        (
            "Seurojentalo",
            "substantiivi",
            "Seurojentalo",
            "Seurojentalo on kylän keskellä.",
            "seurojentalo",
        ),
        # The LLM capitalized the lemma, the text didn't: the FST gives no
        # proper noun reading for "kesällä", so that settles it.
        ("Kesä", "substantiivi", "kesällä", "Satoi paljon kesällä.", "kesä"),
        ("Lahti", "substantiivi", "Lahdessa", "Asun Lahdessa.", "Lahti"),
        # A mid-sentence capital is followed over a lowercase LLM lemma.
        ("lahti", "substantiivi", "Lahdessa", "Asun Lahdessa.", "Lahti"),
        # The surface's other capitalized lemmas are junk splits (Helsing,
        # Turu, Turunen, Po, Porissa) - the LLM's own lemma, confirmed by the
        # FST, is the answer.
        ("Helsinki", "substantiivi", "Helsingissä", "Asun Helsingissä.", "Helsinki"),
        ("Turku", "substantiivi", "Turussa", "Asun Turussa.", "Turku"),
        ("Pori", "substantiivi", "Porissa", "Asun Porissa.", "Pori"),
        # "tulin" is a form of tulla (verb, listed first) and tuli (noun); the
        # LLM's pos says which reading this is.
        ("tulin", "substantiivi", None, None, "tuli"),
        # "tuli" is a form of "tulla" (verb) and the lemma "tuli" (noun). The
        # LLM's pos describes this very reading.
        ("tuleta", "verbi", "tuli", "Hän tuli.", "tulla"),
        # "tuli"/"koski"/"tuuli" are lemmas (nouns) and verb forms. The
        # sentence and the LLM's pos say the verb - the FST's verb lemma, not
        # the noun with a "he came home" example (resolve_note_pos would then
        # have flipped the pos to match the wrong lemma).
        ("tuli", "verbi", "tuli", "Hän tuli kotiin.", "tulla"),
        ("koski", "verbi", "koski", "Hän koski seinää.", "koskea"),
        ("tuuli", "verbi", "tuuli", "Eilen tuuli kovaa.", "tuulla"),
        # "Usko" matches usko and Usko up to case - both nouns. Neither may
        # end up as the answer (or as the whole enum) for a verb: uskoa is the
        # FST's verb lemma of the text's word.
        ("Usko", "verbi", "Usko", "Usko minua!", "uskoa"),
        # No reading of "tuli" is an adjective - the pos is the mistake, and
        # resolve_note_pos() corrects it later; the lemma stays.
        ("tuli", "adjektiivi", None, None, "tuli"),
        # A pattern is a construction, not a lemma.
        ("hakea + partitiivi", None, None, None, "hakea + partitiivi"),
    ],
)
async def test_resolve_note_lemma_settles_without_the_llm(lemma, pos, surface, context, expected):
    client = MagicMock()
    client.responses.create = AsyncMock()

    resolved, usage = await resolve_note_lemma(
        client, make_breaker(), "gpt-5.6-terra", lemma, pos, surface, context, NOW
    )

    assert resolved == ResolvedLemma(expected, in_dictionary=True)
    assert usage is None
    client.responses.create.assert_not_called()


@pytest.mark.parametrize(
    ("lemma", "surface"),
    [
        # Could be slang, a loan or a rare word - saved as is, never rejected.
        ("xyzquu", "xyzquu"),
        # Candidates cached or parked in FSM state before surface_fi existed.
        ("riensiä", None),
    ],
)
async def test_resolve_note_lemma_flags_a_word_the_fst_does_not_know(lemma, surface):
    client = MagicMock()
    client.responses.create = AsyncMock()

    resolved, usage = await resolve_note_lemma(
        client, make_breaker(), "gpt-5.6-terra", lemma, "verbi", surface, None, NOW
    )

    assert resolved == ResolvedLemma(lemma, in_dictionary=False)
    assert usage is None
    client.responses.create.assert_not_called()


def test_of_pos_admits_a_lemma_without_a_known_pos_only_as_a_last_resort(monkeypatch):
    pos_sets = {"talo": {"substantiivi"}, "Seura": set(), "juosta": {"verbi"}}
    monkeypatch.setattr("kielikaveri.ingest.pos_set_for_lemma", pos_sets.__getitem__)

    assert _of_pos(["Seura", "talo", "juosta"], "substantiivi") == ["talo"]
    assert _of_pos(["Seura", "juosta"], "substantiivi") == ["Seura"]
    assert _of_pos(["juosta"], "substantiivi") == []


@pytest.mark.parametrize(
    ("surface", "context", "expected"),
    [
        ("Lahdessa", "Asun Lahdessa.", True),
        ("Kesä", "Kesä on lyhyt.", False),
        ("Kesä", "Satoi. Kesä on lyhyt.", False),
        ("Kesä", '"Kesä on lyhyt", hän sanoi.', False),
        ("Kesä", "Hän sanoi: Kesä on lyhyt.", False),
        ("Turku", "Turku on kaunis, ja Turku on vanha.", True),
        ("Kesä", "Kesäkuu on lyhyt.", False),
        ("kesä", "Pitkä kesä.", False),
        ("Kesä", None, False),
        ("Turku", "Asun Espoossa, Turku on kaukana.", True),
        ("Turku", "Vuonna 1827 Turku paloi.", True),
        # Anything that may start a sentence, a heading or a list item is
        # "don't know", not "proper noun":
        ("Kesä", 'Hän sanoi "Kesä on kiva".', False),
        ("Kesä", "Kesä tuli\nKesä meni.", False),
        ("Kesä", "Vuodenajat\n- Kesä\n- Talvi", False),
        ("Kesä", "🌞 Kesä on täällä!", False),
        ("Kesä", "1) Kesä on lyhyt.", False),
        ("Kesä", "Suomen Kesä ja Talvi", False),
        ("Lahdessa", "Asun Lahdessa", False),
    ],
)
def test_capitalized_mid_sentence(surface, context, expected):
    assert _capitalized_mid_sentence(surface, context) is expected


@pytest.mark.parametrize(
    ("lemma", "surface", "context", "enum", "answer"),
    [
        # "Kesä" is both the common noun and a proper noun to the FST, and a
        # capital at the start of a sentence says nothing - the LLM picks,
        # from exactly those two. Taking the proper noun silently here would
        # key the card apart from an existing "kesä" (the seurojentalo
        # duplicate again).
        ("Kesä", "Kesä", "Kesä on lyhyt.", ["Kesä", "kesä"], "kesä"),
        # Not a sentence start by punctuation, but not evidence of a proper
        # noun either - asked, not silently taken as the proper noun.
        ("Kesä", "Kesä", "Vuodenajat\n- Kesä\n- Talvi", ["Kesä", "kesä"], "kesä"),
        # "tulet" is a form of tulla, tuli and tule. pos rules out the verb;
        # the two nouns are left to the sentence.
        ("tulet", "tulet", "Kaikki tulet sammuivat.", ["tule", "tuli"], "tuli"),
        # "kuusi" is a form of both "kuu" and "kuusi", both nouns - pos can't
        # decide, only the sentence can.
        ("kuusie", "kuusi", "Pihalla kasvaa kuusi.", ["kuu", "kuusi"], "kuusi"),
    ],
)
async def test_resolve_note_lemma_asks_the_llm_with_an_enum_built_from_the_fst(
    lemma, surface, context, enum, answer
):
    client = MagicMock()
    client.responses.create = AsyncMock(return_value=fake_response({"lemma": answer}))

    resolved, usage = await resolve_note_lemma(
        client, make_breaker(), "gpt-5.6-terra", lemma, "substantiivi", surface, context, NOW
    )

    kwargs = client.responses.create.call_args.kwargs
    assert kwargs["text"]["format"]["schema"]["properties"]["lemma"]["enum"] == enum
    assert kwargs["text"]["format"]["strict"] is True
    assert json.loads(kwargs["input"])["example_fi"] == context
    assert resolved == ResolvedLemma(answer, in_dictionary=True)
    assert usage is not None


async def test_resolve_note_lemma_rejects_a_choice_outside_the_fst_set():
    client = MagicMock()
    client.responses.create = AsyncMock(return_value=fake_response({"lemma": "kuusikko"}))

    resolved, _usage = await resolve_note_lemma(
        client, make_breaker(), "gpt-5.6-terra", "kuusie", "substantiivi", "kuusi", None, NOW
    )

    assert resolved == ResolvedLemma("kuusie", in_dictionary=False)


async def test_resolve_note_lemma_does_not_fall_back_to_a_pick_when_the_breaker_is_open():
    client = MagicMock()
    client.responses.create = AsyncMock()
    breaker = CallBreaker(max_calls=0, window=timedelta(minutes=10))

    with pytest.raises(CircuitOpenError):
        await resolve_note_lemma(
            client, breaker, "gpt-5.6-terra", "kuusie", "substantiivi", "kuusi", None, NOW
        )

    client.responses.create.assert_not_called()


# --- resolve_note_forms: pos correction ------------------------------------------


async def test_resolve_note_forms_recovers_the_grammar_forms_for_tuli():
    # Regression for the production bug. Before: the LLM answered verbi for
    # "hän tuli kotiin", generate_forms("tuli", "verbi") returned nothing at
    # all, and the note was saved with empty principal_forms and
    # forms_verified=False - so srs.graduation never issued a grammar card
    # for it. After: the pos is corrected to the lemma's only real one and
    # the full nominal paradigm comes back, FST-verified.
    client = MagicMock()
    client.responses.create = AsyncMock()

    resolved, usage = await resolve_note_forms(
        client,
        make_breaker(),
        "gpt-5.6-terra",
        "tuli",
        "verbi",
        NOW,
        context="Hän tuli kotiin.",
    )

    assert resolved.pos == "substantiivi"
    assert resolved.forms_source == "fst"
    assert resolved.forms_verified is True
    assert resolved.principal_forms["partitiivi"] == "tulta"
    assert resolved.principal_forms["genetiivi"] == "tulen"
    assert usage is None
    client.responses.create.assert_not_called()


async def test_resolve_note_forms_reports_the_pos_it_actually_used():
    client = MagicMock()
    client.responses.create = AsyncMock()

    resolved, _usage = await resolve_note_forms(
        client, make_breaker(), "gpt-5.6-terra", "hakea", "verbi", NOW, context="Haen töitä."
    )

    assert resolved.pos == "verbi"
    assert resolved.principal_forms["preesens_1s"] == "haen"


async def test_resolve_note_forms_asks_before_switching_a_genuinely_ambiguous_lemma():
    # "hakea" is the multi-pos case: the code must not silently take the
    # verb just because it is the bigger forms table or the first reading.
    client = MagicMock()
    client.responses.create = AsyncMock(return_value=fake_response({"pos": "verbi"}))

    resolved, usage = await resolve_note_forms(
        client, make_breaker(), "gpt-5.6-terra", "hakea", "adverbi", NOW, context="Haen töitä."
    )

    assert client.responses.create.await_count == 1
    assert (
        client.responses.create.call_args.kwargs["text"]["format"]["name"]
        == "kielikaveri_pos_choice"
    )
    assert resolved.pos == "verbi"
    assert resolved.forms_verified is True
    assert usage is not None  # the pos tie-break is billed like any other call


async def test_resolve_note_forms_unknown_lemma_keeps_its_old_behaviour():
    # An unknown word still degrades the same way it did before the pos
    # check existed: no correction, no crash, forms_verified=False.
    client = MagicMock()
    client.responses.create = AsyncMock()

    resolved, usage = await resolve_note_forms(
        client, make_breaker(), "gpt-5.6-terra", "xyzquu", "substantiivi", NOW
    )

    assert resolved.pos == "substantiivi"
    assert resolved.forms_source == "llm"
    assert resolved.forms_verified is False
    assert resolved.principal_forms == {}
    assert usage is None
    client.responses.create.assert_not_called()


# --- application-level logging -----------------------------------------------------


# The fixed field set every op=llm.request / op=llm.response must carry,
# regardless of which LLM call produced it - this is what _log_llm_request/
# _log_llm_response exist to guarantee structurally, not just by convention.
_LLM_REQUEST_CORE_FIELDS = {"event", "op", "model"}
_LLM_RESPONSE_CORE_FIELDS = {
    "event",
    "op",
    "model",
    "duration_ms",
    "input_tokens",
    "output_tokens",
    "total_tokens",
}


def test_log_llm_request_always_carries_the_core_fields(caplog):
    with caplog.at_level(logging.DEBUG, logger="kielikaveri.ingest"):
        _log_llm_request("some_future_op", "gpt-5.6-terra", extra_field="whatever")

    fields = log_fields(caplog.records[0].message)
    assert _LLM_REQUEST_CORE_FIELDS <= fields.keys()
    assert fields["op"] == "some_future_op"
    assert fields["model"] == "gpt-5.6-terra"


def test_log_llm_response_always_carries_the_core_fields(caplog):
    usage = TokenUsage(input_tokens=1, output_tokens=2, total_tokens=3)

    with caplog.at_level(logging.INFO, logger="kielikaveri.ingest"):
        _log_llm_response("some_future_op", "gpt-5.6-terra", 42, usage, extra_field="whatever")

    fields = log_fields(caplog.records[0].message)
    assert _LLM_RESPONSE_CORE_FIELDS <= fields.keys()
    assert fields["duration_ms"] == "42"
    assert fields["total_tokens"] == "3"


async def test_llm_response_core_fields_match_across_different_ops(caplog):
    """The actual regression this guards against: resolve_ambiguous_forms and
    choose_pos are two independent call sites - nothing but _log_llm_response
    stops one of them from quietly dropping a field (e.g. model, or
    total_tokens) that the other still has."""
    breaker = make_breaker()
    found = {}
    calls = {
        "resolve_ambiguous_forms": (
            {"monikon_genetiivi": "hampaiden"},
            lambda client: resolve_ambiguous_forms(
                client,
                breaker,
                "gpt-5.6-terra",
                "hammas",
                "substantiivi",
                {"monikon_genetiivi": ["hampaiden"]},
                NOW,
            ),
        ),
        "choose_pos": (
            {"pos": "verbi"},
            lambda client: choose_pos(
                client, breaker, "gpt-5.6-terra", "hakea", ["verbi", "substantiivi"], None, NOW
            ),
        ),
    }
    for op, (answer, call) in calls.items():
        client = MagicMock()
        client.responses.create = AsyncMock(return_value=fake_response(answer))
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="kielikaveri.ingest"):
            await call(client)
        found[op] = log_fields(
            next(r.message for r in caplog.records if "event=llm.response" in r.message)
        )

    # Same core field set present on both - the exact values differ (different
    # calls), but neither op is missing a field the other one has.
    for fields in found.values():
        assert _LLM_RESPONSE_CORE_FIELDS <= fields.keys()


async def test_resolve_note_forms_fst_only_logs_fst_resolve_from_morphology(caplog):
    client = MagicMock()
    client.responses.create = AsyncMock()
    breaker = make_breaker()

    with caplog.at_level(logging.DEBUG, logger="finn_cards.morphology"):
        await resolve_note_forms(client, breaker, "gpt-5.6-terra", "hakea", "verbi", NOW)

    events = [log_fields(r.message) for r in caplog.records]
    resolve_events = [f for f in events if f.get("event") == "fst.resolve"]
    assert len(resolve_events) == 1
    assert resolve_events[0]["lemma"] == "hakea"
    assert resolve_events[0]["forms_source"] == "fst"


async def test_resolve_note_forms_ambiguous_logs_debug_not_warning(caplog):
    client = MagicMock()
    client.responses.create = AsyncMock(
        return_value=fake_response({"monikon_genetiivi": "hampaiden"})
    )
    breaker = make_breaker()

    with caplog.at_level(logging.DEBUG, logger="kielikaveri.ingest"):
        await resolve_note_forms(client, breaker, "gpt-5.6-terra", "hammas", "substantiivi", NOW)

    ambiguous = [
        r
        for r in caplog.records
        if log_fields(r.message).get("event") == "resolve_note_forms.ambiguous"
    ]
    assert len(ambiguous) == 1
    assert ambiguous[0].levelno == logging.DEBUG


async def test_resolve_note_forms_missing_table_logs_warning_fallback(caplog):
    client = MagicMock()
    client.responses.create = AsyncMock()
    breaker = make_breaker()

    with caplog.at_level(logging.WARNING, logger="kielikaveri.ingest"):
        await resolve_note_forms(client, breaker, "gpt-5.6-terra", "kuitenkin", "adverbi", NOW)

    fallbacks = [
        log_fields(r.message)
        for r in caplog.records
        if log_fields(r.message).get("event") == "resolve_note_forms.fallback"
    ]
    assert len(fallbacks) == 1
    assert fallbacks[0]["reason"] == "no_fst_table"


async def test_resolve_note_forms_handles_a_missing_pos():
    # Strict mode drops schema.json's "kind=word requires pos" allOf, so the
    # LLM can hand back pos=None even for kind="word" - must degrade too.
    client = MagicMock()
    client.responses.create = AsyncMock()
    breaker = make_breaker()

    resolved, usage = await resolve_note_forms(client, breaker, "gpt-5.6-terra", "hakea", None, NOW)

    assert resolved.forms_source == "llm"
    assert resolved.forms_verified is False
    assert usage is None
    client.responses.create.assert_not_called()


async def test_resolve_ambiguous_forms_schema_only_allows_the_fst_candidates():
    client = MagicMock()
    client.responses.create = AsyncMock(
        return_value=fake_response({"monikon_genetiivi": "hampaiden"})
    )
    breaker = make_breaker()

    chosen, _usage = await resolve_ambiguous_forms(
        client,
        breaker,
        "gpt-5.6-terra",
        "hammas",
        "substantiivi",
        {"monikon_genetiivi": ["hampaitten", "hampaiden"]},
        NOW,
    )

    assert chosen == {"monikon_genetiivi": "hampaiden"}
    schema = client.responses.create.call_args.kwargs["text"]["format"]["schema"]
    assert schema["properties"]["monikon_genetiivi"]["enum"] == ["hampaitten", "hampaiden"]


# --- build_full_note ---------------------------------------------------------------


def test_build_full_note_fills_in_the_fst_only_fields():
    from kielikaveri.ingest import ResolvedForms

    candidate = {
        "lemma": "hakea",
        "pos": "verbi",
        "translation_ru": "искать",
        "example_fi": "Haen töitä.",
        "example_ru": "Я ищу работу.",
        "kind": "word",
        "meta": {"topics": ["työnhaku"]},
    }
    resolved = ResolvedForms({"preesens_1s": "haen"}, "fst", True)

    note = build_full_note(candidate, resolved)

    assert note["meta"]["principal_forms"] == {"preesens_1s": "haen"}
    assert note["meta"]["forms_source"] == "fst"
    assert note["meta"]["forms_verified"] is True
    assert note["meta"]["origin"] == "text"
    assert note["meta"]["topics"] == ["työnhaku"]


def test_build_full_note_pattern_kind_gets_placeholder_forms():
    candidate = {
        "lemma": "hakea + partitiivi",
        "pos": None,
        "translation_ru": "искать + партитив",
        "example_fi": "Haen töitä.",
        "example_ru": "Я ищу работу.",
        "kind": "pattern",
        "meta": {},
    }

    note = build_full_note(candidate, None)

    assert note["meta"]["principal_forms"] == {}
    assert note["meta"]["forms_source"] == "llm"
    assert note["meta"]["forms_verified"] is False


# --- existing_note_keys -------------------------------------------------------------


async def test_existing_note_keys_scopes_to_the_deck(session_factory):
    # Dedup is per deck: the same word may live in another deck.
    async with session_factory() as session:
        decks = [Deck(user_id=1, name="Общая"), Deck(user_id=1, name="YKI")]
        session.add_all(decks)
        await session.flush()
        for deck, lemma in zip(decks, ("hakea", "pitää"), strict=True):
            session.add(
                Note(
                    user_id=1,
                    deck_id=deck.id,
                    lemma=lemma,
                    pos="verbi",
                    translation_ru="-",
                    example_fi="-",
                    example_ru="-",
                    kind=NoteKind.word,
                    meta={},
                )
            )
        await session.commit()
        keys = await existing_note_keys(session, 1, decks[0].id)

    assert keys == {("hakea", "verbi")}
