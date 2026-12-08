"""cards_save: one candidate saved as a note without UI (plan
2026-11-20-kirjakaveri-reader, "П4") - the steps /add has always run, shared
with the reader's ➕. The FST is real; OpenAI is a fake that must not be
called for these words."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import jsonschema
import openai
import pytest
from conftest import add_users, copy_db
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from kielikaveri import cards_save
from kielikaveri.cards_save import (
    REASON_BREAKER,
    REASON_INVALID,
    REASON_OPENAI,
    DedupState,
    SaveStatus,
    SettledCandidate,
    save_candidate,
    settle_lemma,
    store_note,
)
from kielikaveri.db.decks import create_deck
from kielikaveri.db.engine import make_engine, make_session_factory
from kielikaveri.db.models import Card, Note
from kielikaveri.ingest import SURFACE_FIELD, ResolvedForms, existing_note_keys
from kielikaveri.llm.breaker import CallBreaker, CircuitOpenError

USER = 1
NOW = datetime(2026, 11, 25, 10, 0, tzinfo=UTC)
MODEL = "gpt-test"

CANDIDATE = {
    "kind": "word",
    "lemma": "talo",
    "pos": "substantiivi",
    "translation_ru": "дом",
    "example_fi": "Talo on vanha.",
    "example_ru": "Дом старый.",
    SURFACE_FIELD: "talossa",
}


class NoOpenAI:
    """Any call is a test failure: the FST decides these words alone."""

    def __init__(self):
        self.responses = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs):
        raise AssertionError("OpenAI must not be called")


@pytest.fixture
async def session_factory(db_template, tmp_path):
    engine = make_engine(copy_db(db_template, tmp_path / "test.db"))
    factory = make_session_factory(engine)
    await add_users(factory, USER)
    yield factory
    await engine.dispose()


@pytest.fixture
async def deck_id(session_factory):
    async with session_factory() as session:
        deck = await create_deck(session, USER, "Kirja - гл.1")
        await session.commit()
        return deck.id


def breaker() -> CallBreaker:
    return CallBreaker(60, timedelta(minutes=10))


async def save(session_factory, deck_id, candidate=CANDIDATE, dedup=None, **kwargs):
    return await save_candidate(
        session_factory,
        kwargs.pop("client", NoOpenAI()),
        kwargs.pop("breaker", breaker()),
        MODEL,
        USER,
        deck_id,
        candidate,
        dedup if dedup is not None else DedupState(set()),
        NOW,
        **kwargs,
    )


async def notes(session_factory) -> list[Note]:
    async with session_factory() as session:
        return list((await session.scalars(select(Note))).all())


async def test_a_new_word_is_saved_with_fst_forms(session_factory, deck_id):
    outcome = await save(session_factory, deck_id)

    assert outcome.status is SaveStatus.saved
    assert outcome.lemma == "talo"
    assert outcome.translation_ru == "дом"
    assert outcome.in_dictionary is True
    [note] = await notes(session_factory)
    assert (note.lemma, note.pos, note.deck_id) == ("talo", "substantiivi", deck_id)
    assert note.example_fi == "Talo on vanha."
    assert note.meta["origin"] == "text"
    assert note.meta["forms_source"] == "fst"
    assert note.meta["principal_forms"]


class FormChoiceOpenAI:
    """Answers resolve_ambiguous_forms' call: the first FST candidate of
    each form it is asked about."""

    def __init__(self):
        self.requests: list[dict] = []
        self.responses = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs):
        self.requests.append(kwargs)
        properties = kwargs["text"]["format"]["schema"]["properties"]
        chosen = {name: spec["enum"][0] for name, spec in properties.items()}
        return SimpleNamespace(
            output_text=json.dumps(chosen, ensure_ascii=False),
            usage=SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2),
        )


async def test_add_still_asks_the_llm_to_choose_a_form(session_factory, deck_id):
    # The reader's lemma edit runs resolve_note_forms without a client when
    # it has no key (plan П8, 8.5.2); /add always hands its client in and
    # keeps asking the LLM where the FST gives several candidates.
    client = FormChoiceOpenAI()
    candidate = {
        **CANDIDATE,
        "lemma": "hammas",
        "example_fi": "Hammas sattuu.",
        SURFACE_FIELD: "hammas",
    }

    outcome = await save(session_factory, deck_id, candidate, client=client)

    assert outcome.status is SaveStatus.saved
    [request] = client.requests
    assert "monikon_genetiivi" in request["text"]["format"]["schema"]["properties"]
    [note] = await notes(session_factory)
    assert note.meta["forms_source"] == "fst+llm"
    assert note.meta["forms_verified"] is True


async def test_no_cards_are_created_learn_does_that(session_factory, deck_id):
    await save(session_factory, deck_id)

    async with session_factory() as session:
        assert (await session.scalars(select(Card))).all() == []


async def test_an_inflected_lemma_is_saved_under_the_fsts(session_factory, deck_id):
    outcome = await save(session_factory, deck_id, {**CANDIDATE, "lemma": "talossa"})

    assert outcome.status is SaveStatus.saved
    assert outcome.lemma == "talo"


async def test_a_word_already_in_the_deck_is_a_duplicate(session_factory, deck_id):
    dedup = DedupState({("talo", "substantiivi")})

    outcome = await save(session_factory, deck_id, dedup=dedup)

    assert outcome.status is SaveStatus.duplicate
    assert outcome.lemma == "talo"
    assert await notes(session_factory) == []


async def test_the_batch_dedups_itself(session_factory, deck_id):
    dedup = DedupState(set())
    first = await save(session_factory, deck_id, dedup=dedup)
    second = await save(session_factory, deck_id, dedup=dedup)

    assert (first.status, second.status) == (SaveStatus.saved, SaveStatus.duplicate)


async def test_losing_the_race_to_the_index_is_a_duplicate(session_factory, deck_id):
    # Both saves passed the Python check (separate dedup states): the
    # unique index turns the second INSERT away.
    first = await save(session_factory, deck_id, dedup=DedupState(set()))
    second = await save(session_factory, deck_id, dedup=DedupState(set()))

    assert first.status is SaveStatus.saved
    assert second.status is SaveStatus.duplicate
    assert len(await notes(session_factory)) == 1


async def test_another_integrity_error_is_raised(session_factory, deck_id):
    # A broken foreign key is a bug, not a duplicate.
    with pytest.raises(IntegrityError, match="FOREIGN KEY"):
        await save(session_factory, "no-such-deck")


async def test_the_breaker_is_a_failure_with_its_reason(session_factory, deck_id):
    async def tripped(*args, **kwargs):
        raise CircuitOpenError("stop")

    settled = SettledCandidate(dict(CANDIDATE), True)
    outcome = await store_note(
        session_factory,
        NoOpenAI(),
        breaker(),
        MODEL,
        USER,
        deck_id,
        settled,
        DedupState(set()),
        NOW,
        resolve_forms=tripped,
    )

    assert outcome.status is SaveStatus.failed
    assert outcome.reason == REASON_BREAKER
    assert isinstance(outcome.error, CircuitOpenError)


async def test_the_breaker_while_settling_the_lemma_is_a_failure(monkeypatch):
    # Step 1 too: a tripped breaker never reaches the save as an exception.
    async def tripped(*args, **kwargs):
        raise CircuitOpenError("stop")

    monkeypatch.setattr(cards_save, "resolve_note_lemma", tripped)

    outcome = await settle_lemma(
        NoOpenAI(), breaker(), MODEL, dict(CANDIDATE), DedupState(set()), NOW
    )

    assert (outcome.status, outcome.reason) == (SaveStatus.failed, REASON_BREAKER)


async def test_openai_failure_is_a_failure_with_its_reason(session_factory, deck_id):
    async def broken(*args, **kwargs):
        raise openai.APIConnectionError(request=SimpleNamespace())

    outcome = await store_note(
        session_factory,
        NoOpenAI(),
        breaker(),
        MODEL,
        USER,
        deck_id,
        SettledCandidate(dict(CANDIDATE), True),
        DedupState(set()),
        NOW,
        resolve_forms=broken,
    )

    assert outcome.status is SaveStatus.failed
    assert outcome.reason == REASON_OPENAI


async def test_invalid_note_is_a_failure(session_factory, deck_id):
    outcome = await save(session_factory, deck_id, {**CANDIDATE, "example_fi": 5})

    assert outcome.status is SaveStatus.failed
    assert outcome.reason == REASON_INVALID
    assert isinstance(outcome.error, jsonschema.ValidationError)
    assert await notes(session_factory) == []


async def test_the_pos_fixed_by_the_fst_is_saved_and_dedup_rerun(session_factory, deck_id):
    async def as_adjective(*args, **kwargs):
        return ResolvedForms({"partitiivi": "taloa"}, "fst", True, "adjektiivi"), None

    dedup = DedupState({("talo", "adjektiivi")})
    outcome = await store_note(
        session_factory,
        NoOpenAI(),
        breaker(),
        MODEL,
        USER,
        deck_id,
        SettledCandidate(dict(CANDIDATE), True),
        dedup,
        NOW,
        resolve_forms=as_adjective,
    )

    assert outcome.status is SaveStatus.duplicate


async def test_context_overrides_the_example_for_the_lemma(session_factory, deck_id):
    seen = {}

    async def spy(client, breaker, model, lemma, pos, now, context=None):
        seen["context"] = context
        return ResolvedForms({}, "llm", False, pos), None

    dedup = DedupState(set())
    settled = await settle_lemma(
        NoOpenAI(), breaker(), MODEL, CANDIDATE, dedup, NOW, context="Hän asuu talossa."
    )
    assert isinstance(settled, SettledCandidate)
    await store_note(
        session_factory,
        NoOpenAI(),
        breaker(),
        MODEL,
        USER,
        deck_id,
        settled,
        dedup,
        NOW,
        context="Hän asuu talossa.",
        resolve_forms=spy,
    )

    assert seen["context"] == "Hän asuu talossa."


# --- the same word twice, saved concurrently (two ➕ taps, two devices) -------


async def test_two_concurrent_saves_of_one_word_leave_one_note(
    session_factory, deck_id, monkeypatch
):
    """Both saves read the deck's keys (empty) and pass the Python dedup
    check before either inserts: without uq_notes_user_deck_lemma_pos the
    deck gets the word twice."""
    # Hold both saves between their dedup lookup and their INSERT. The
    # barrier wraps resolve_note_lemma, which settle_lemma looks up at call
    # time (store_note's resolve_forms default is bound at import); the real
    # FST still settles the lemma behind it.
    barrier = asyncio.Barrier(2)
    real_resolve_note_lemma = cards_save.resolve_note_lemma

    async def resolve_at_the_barrier(*args, **kwargs):
        await barrier.wait()
        return await real_resolve_note_lemma(*args, **kwargs)

    monkeypatch.setattr(cards_save, "resolve_note_lemma", resolve_at_the_barrier)

    async def tap():
        async with session_factory() as session:
            dedup = DedupState(await existing_note_keys(session, USER, deck_id=deck_id))
        return await save(session_factory, deck_id, dedup=dedup)

    outcomes = await asyncio.gather(tap(), tap())

    assert sorted(o.status.value for o in outcomes) == ["duplicate", "saved"]
    assert [n.lemma for n in await notes(session_factory)] == ["talo"]


# --- the FST's verdicts at the save itself (the ones /add relies on too) -----


async def test_a_word_the_fst_does_not_know_is_saved_flagged(session_factory, deck_id):
    """A word the FST can't analyze (slang, a loan) is kept under the
    LLM's lemma, but with in_dictionary False - the reader warns about it."""
    candidate = {
        **CANDIDATE,
        "lemma": "blorptiikka",
        "example_fi": "Blorptiikka on outo.",
        SURFACE_FIELD: "blorptiikka",
    }

    outcome = await save(session_factory, deck_id, candidate)

    assert outcome.status is SaveStatus.saved
    assert outcome.in_dictionary is False
    assert [n.lemma for n in await notes(session_factory)] == ["blorptiikka"]


TOITA = {
    **CANDIDATE,
    "lemma": "töitä",
    "translation_ru": "работа",
    "example_fi": "Haen töitä.",
    "example_ru": "Я ищу работу.",
    SURFACE_FIELD: "töitä",
}


async def test_an_inflected_form_is_a_duplicate_of_its_fst_lemma(session_factory, deck_id):
    """ "töitä" from the text dedups against "työ" already in the deck: the
    check compares the FST's lemma, not the LLM's raw string."""
    dedup = DedupState(set())
    first = await save(session_factory, deck_id, TOITA, dedup, client=FormChoiceOpenAI())
    async with session_factory() as session:
        dedup = DedupState(await existing_note_keys(session, USER, deck_id=deck_id))
    second = await save(session_factory, deck_id, TOITA, dedup)

    assert (first.status, first.lemma) == (SaveStatus.saved, "työ")
    assert (second.status, second.lemma) == (SaveStatus.duplicate, "työ")
    assert [n.lemma for n in await notes(session_factory)] == ["työ"]
