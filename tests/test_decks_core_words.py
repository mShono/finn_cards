"""decks_core: what the bot's old deck screens, ✍️ edit and /delete checked
through their handlers (bot/decks.py, bot/edit.py, bot/add.py's
delete_confirm - gone in П6/К4), moved onto the core the reader runs on.
The deck list and its counters, a deck's pages, a translation and a lemma
edit (the clash rules, the forms of the new lemma, a failed recompute),
deleting a word. No aiogram, no HTTP (tests/test_reader_decks.py covers
/api on top of it); the lemma edit runs on the real FST and the real
resolve_note_forms, OpenAI replaced at the client only."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import openai
import pytest
from conftest import add_users
from sqlalchemy import func, select

from finn_cards.morphology import NOMINAL_FORMS, VERB_FORMS, generate_forms
from kielikaveri.db.decks import create_deck
from kielikaveri.db.engine import create_all, make_engine, make_session_factory
from kielikaveri.db.models import Card, CardStatus, CardType, Deck, Note, NoteKind, Review
from kielikaveri.decks_core import (
    DuplicateNoteError,
    count_deck_notes,
    deck_notes,
    deck_summaries,
    delete_note,
    find_lemma_clash,
    needs_forms,
    new_deck,
    own_deck,
    save_lemma,
    set_translation,
    settle_lemma,
)
from kielikaveri.ingest import ResolvedForms, resolve_note_forms
from kielikaveri.llm.breaker import CallBreaker, CircuitOpenError

OWNER, STRANGER = 1, 2
NOW = datetime(2026, 8, 27, 10, 0, tzinfo=UTC)


@pytest.fixture
async def session_factory(tmp_path):
    engine = make_engine(f"sqlite+aiosqlite:///{tmp_path}/test.db")
    await create_all(engine)
    session_factory = make_session_factory(engine)
    await add_users(session_factory, OWNER, STRANGER)
    yield session_factory
    await engine.dispose()


def make_breaker(max_calls: int = 60) -> CallBreaker:
    return CallBreaker(max_calls=max_calls, window=timedelta(minutes=10))


def make_client(create: AsyncMock | None = None) -> SimpleNamespace:
    # The only mocked boundary on the real-FST path: the OpenAI client itself.
    return SimpleNamespace(responses=SimpleNamespace(create=create or AsyncMock()))


def fake_llm_response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(
        output_text=json.dumps(payload, ensure_ascii=False),
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
    )


async def add_note(session_factory, **overrides) -> Note:
    defaults = {
        "id": "n1",
        "user_id": OWNER,
        "lemma": "hakea",
        "pos": "verbi",
        "translation_ru": "искать",
        "example_fi": "Haen töitä.",
        "example_ru": "Я ищу работу.",
        "kind": NoteKind.word,
        "meta": {"cefr": "B1"},
    }
    async with session_factory() as session:
        note = Note(**{**defaults, **overrides})
        session.add(note)
        await session.commit()
    return note


async def add_decks(session_factory, *deck_ids: str) -> None:
    async with session_factory() as session:
        session.add_all(Deck(id=deck_id, user_id=OWNER, name=deck_id) for deck_id in deck_ids)
        await session.commit()


async def load(session_factory, note_id: str = "n1") -> Note | None:
    async with session_factory() as session:
        return await session.get(Note, note_id)


def fst_meta(lemma: str, pos: str) -> dict:
    # What /add stores for a verified note - built by the real FST, so a
    # stale set in a test is exactly the one production would have kept.
    result = generate_forms(lemma, pos)
    assert not result.ambiguous
    return {
        "principal_forms": result.principal_forms,
        "forms_source": "fst",
        "forms_verified": True,
    }


async def edit_lemma(
    session_factory,
    raw_value: str,
    client=None,
    breaker: CallBreaker | None = None,
    note_id: str = "n1",
    resolve=resolve_note_forms,
):
    """A lemma edit the way the core is meant to be driven (reader/decks.py's
    _set_lemma, the bot's old _apply_lemma_edit): settle, look for a clash,
    the forms of the new lemma, save. "clash" - refused before the save;
    otherwise save_lemma's result. A failed recompute saves with no forms
    (resolved=None), as the bot did."""
    async with session_factory() as session:
        note = await session.get(Note, note_id)
        new_lemma = settle_lemma(note, raw_value)
        if await find_lemma_clash(session, note, new_lemma) is not None:
            return "clash"
    resolved = None
    if needs_forms(note):
        try:
            resolved, _usage = await resolve(
                client or make_client(),
                breaker or make_breaker(),
                "gpt-test",
                new_lemma,
                note.pos,
                NOW,
                context=note.example_fi,
            )
        except (CircuitOpenError, openai.APIError):
            resolved = None
    async with session_factory() as session:
        return await save_lemma(session, note_id, new_lemma, resolved, NOW)


# --- the deck list ---------------------------------------------------------------------


async def test_deck_summaries_names_every_deck_with_its_counts(session_factory):
    async with session_factory() as session:
        deck = await create_deck(session, OWNER, "Общая")
        await session.commit()
    await add_note(session_factory, deck_id=deck.id)
    async with session_factory() as session:
        session.add(
            Card(
                id="c1",
                note_id="n1",
                user_id=OWNER,
                type=CardType.recognition,
                due=NOW - timedelta(days=1),
            )
        )
        await session.commit()

        (summary,) = await deck_summaries(session, OWNER, NOW)

    assert (summary.deck.name, summary.notes, summary.counters.due) == ("Общая", 1, 1)


async def test_deck_summaries_creates_общая_for_a_fresh_user_and_lists_it(session_factory):
    # Regression: get_or_create_default_deck() creates "Общая" as a side
    # effect - the list must show that same deck, not the empty one before.
    async with session_factory() as session:
        summaries = await deck_summaries(session, OWNER, NOW)

    assert [s.deck.name for s in summaries] == ["Общая"]
    async with session_factory() as session:
        assert await session.scalar(select(func.count()).select_from(Deck)) == 1


async def test_counts_are_per_deck_and_per_kind_of_card(session_factory):
    async with session_factory() as session:
        deck_a = await create_deck(session, OWNER, "Общая")
        deck_b = await create_deck(session, OWNER, "Из книги")
        await session.commit()
    await add_note(session_factory, id="na", lemma="sana-a", deck_id=deck_a.id)
    await add_note(session_factory, id="nb", lemma="sana-b", deck_id=deck_b.id)
    past = NOW - timedelta(days=1)
    async with session_factory() as session:
        # Deck A: 1 due card. Deck B: 3 due cards and 2 unopened forms.
        session.add(Card(id="a0", note_id="na", user_id=OWNER, type=CardType.recognition, due=past))
        for i in range(3):
            session.add(
                Card(id=f"b{i}", note_id="nb", user_id=OWNER, type=CardType.recognition, due=past)
            )
        for i in range(2):
            session.add(
                Card(
                    id=f"bf{i}",
                    note_id="nb",
                    user_id=OWNER,
                    type=CardType.inflection,
                    form="genetiivi",
                    due=past,
                    status=CardStatus.not_introduced,
                )
            )
        await session.commit()

        summaries = {s.deck.name: s for s in await deck_summaries(session, OWNER, NOW)}

    assert (summaries["Общая"].notes, summaries["Общая"].counters.due) == (1, 1)
    assert (summaries["Общая"].counters.introduced, summaries["Общая"].counters.not_introduced) == (
        1,
        0,
    )
    assert (summaries["Из книги"].notes, summaries["Из книги"].counters.due) == (1, 3)
    assert summaries["Из книги"].counters.not_introduced == 2


async def test_new_deck_creates_it(session_factory):
    async with session_factory() as session:
        deck = await new_deck(session, OWNER, "Из книги")

    async with session_factory() as session:
        assert (await session.get(Deck, deck.id)).name == "Из книги"


# --- a deck's words --------------------------------------------------------------------


async def test_someone_elses_note_in_the_deck_is_not_counted_nor_listed(session_factory):
    # Shouldn't exist (add_deck_choice checks the deck's owner), but deck_id
    # is no proof of whose note it is.
    async with session_factory() as session:
        deck = await create_deck(session, OWNER, "Общая")
        await session.commit()
    await add_note(session_factory, id="own", deck_id=deck.id)
    await add_note(
        session_factory, id="foreign", user_id=STRANGER, lemma="naapuri", deck_id=deck.id
    )

    async with session_factory() as session:
        assert await count_deck_notes(session, OWNER, deck.id) == 1
        assert [n.id for n in await deck_notes(session, OWNER, deck.id, 0, 40)] == ["own"]


async def test_deck_notes_pages_newest_first_without_overlap(session_factory):
    async with session_factory() as session:
        deck = await create_deck(session, OWNER, "Большая")
        await session.commit()
    for n in range(5):
        await add_note(
            session_factory,
            id=f"n{n}",
            lemma=f"sana{n}",
            deck_id=deck.id,
            created_at=NOW + timedelta(minutes=n),
        )

    async with session_factory() as session:
        first = await deck_notes(session, OWNER, deck.id, 0, 3)
        second = await deck_notes(session, OWNER, deck.id, 3, 3)
        past_the_end = await deck_notes(session, OWNER, deck.id, 9, 3)

    assert [n.id for n in first] == ["n4", "n3", "n2"]
    assert [n.id for n in second] == ["n1", "n0"]
    assert past_the_end == []


async def test_own_deck_refuses_someone_elses(session_factory):
    async with session_factory() as session:
        deck = await create_deck(session, STRANGER, "Чужая")
        await session.commit()

        assert await own_deck(session, OWNER, deck.id) is None
        assert (await own_deck(session, STRANGER, deck.id)).name == "Чужая"


# --- translation -----------------------------------------------------------------------


async def test_set_translation_saves_and_gives_back_the_old_one(session_factory):
    await add_note(session_factory)

    async with session_factory() as session:
        note, old = await set_translation(session, OWNER, "n1", "подавать заявление")

    assert old == "искать"
    assert note.translation_ru == "подавать заявление"
    assert (await load(session_factory)).translation_ru == "подавать заявление"


async def test_set_translation_of_someone_elses_or_a_missing_note_is_none(session_factory):
    await add_note(session_factory)

    async with session_factory() as session:
        assert await set_translation(session, STRANGER, "n1", "чужое") is None
        assert await set_translation(session, OWNER, "gone", "x") is None

    assert (await load(session_factory)).translation_ru == "искать"


# --- lemma: the forms of the new one ---------------------------------------------------


async def test_lemma_edit_recomputes_the_forms_on_the_fst_alone(session_factory):
    # Same part of speech on both sides, so only the lemma is under test here.
    await add_note(
        session_factory,
        lemma="puhua",
        translation_ru="говорить",
        example_fi="Puhun suomea.",
        meta={"cefr": "B1", **fst_meta("puhua", "verbi")},
    )
    client = make_client()

    saved = await edit_lemma(session_factory, "hakea", client)

    assert saved.old_lemma == "puhua"
    note = await load(session_factory)
    assert (note.lemma, note.pos) == ("hakea", "verbi")
    assert note.meta["principal_forms"] == {
        "preesens_1s": "haen",
        "preesens_3s": "hakee",
        "imperfekti_3s": "haki",
        "konditionaali_1s": "hakisin",
        "imperatiivi_2s": "hae",
        "nut_partisiippi": "hakenut",
        "passiivi": "haetaan",
    }
    assert note.meta["forms_source"] == "fst"
    assert note.meta["forms_verified"] is True
    assert note.meta["cefr"] == "B1"  # untouched fields survive the meta rewrite
    client.responses.create.assert_not_called()  # FST alone was enough


async def test_lemma_edit_saves_the_pos_the_new_lemma_resolved_to(session_factory):
    # hakea (verbi) -> talo: the FST only knows talo as a noun, so the forms
    # are nominal ones and the note must say substantiivi, not keep verbi.
    await add_note(session_factory, meta={"cefr": "B1", **fst_meta("hakea", "verbi")})
    client = make_client()

    await edit_lemma(session_factory, "talo", client)

    note = await load(session_factory)
    assert (note.lemma, note.pos) == ("talo", "substantiivi")
    forms = note.meta["principal_forms"]
    assert set(forms) == set(NOMINAL_FORMS)
    assert not set(forms) & set(VERB_FORMS)  # nothing left of hakea's verb table
    assert (forms["nominatiivi"], forms["genetiivi"], forms["partitiivi"]) == (
        "talo",
        "talon",
        "taloa",
    )
    assert "haen" not in forms.values()
    assert (note.meta["forms_source"], note.meta["forms_verified"]) == ("fst", True)
    assert note.meta["cefr"] == "B1"
    client.responses.create.assert_not_called()


async def test_lemma_edit_to_an_ambiguous_lemma_asks_the_llm_about_the_new_one(session_factory):
    # talo (substantiivi) -> mennä: POS flips to verbi, and two of mennä's
    # forms are FST-ambiguous, so the tie-break call goes out - for mennä,
    # with mennä's own FST candidates, and its answer lands on the note.
    await add_note(
        session_factory,
        lemma="talo",
        pos="substantiivi",
        translation_ru="дом",
        example_fi="Talo on iso.",
        meta=fst_meta("talo", "substantiivi"),
    )
    client = make_client(
        AsyncMock(
            return_value=fake_llm_response({"preesens_1s": "menen", "imperatiivi_2s": "mene"})
        )
    )

    await edit_lemma(session_factory, "mennä", client)

    note = await load(session_factory)
    assert (note.lemma, note.pos) == ("mennä", "verbi")
    assert note.meta["principal_forms"] == {
        "preesens_1s": "menen",
        "preesens_3s": "menee",
        "imperfekti_3s": "meni",
        "konditionaali_1s": "menisin",
        "imperatiivi_2s": "mene",
        "nut_partisiippi": "mennyt",
        "passiivi": "mennään",
    }
    assert (note.meta["forms_source"], note.meta["forms_verified"]) == ("fst+llm", True)
    client.responses.create.assert_awaited_once()
    request = client.responses.create.call_args.kwargs
    assert "'mennä' (verbi)" in request["instructions"]
    assert json.loads(request["input"]) == {
        "preesens_1s": ["meen", "menen"],
        "imperatiivi_2s": ["mee", "mene"],
    }


@pytest.mark.parametrize("failure", ["breaker", "openai"])
async def test_a_new_lemma_saved_without_its_forms_drops_the_old_lemmas(session_factory, failure):
    # hakea's verified forms must not survive under the lemma mennä: the
    # inflection card would ask "mennä → 1s" and reveal "haen".
    await add_note(session_factory, meta={"cefr": "B1", **fst_meta("hakea", "verbi")})
    if failure == "breaker":
        client, breaker = make_client(), make_breaker(max_calls=0)
    else:
        client = make_client(
            AsyncMock(side_effect=openai.APIConnectionError(request=SimpleNamespace()))
        )
        breaker = make_breaker()

    await edit_lemma(session_factory, "mennä", client, breaker)

    note = await load(session_factory)
    assert (note.lemma, note.pos) == ("mennä", "verbi")
    assert note.meta == {"cefr": "B1"}
    if failure == "breaker":
        client.responses.create.assert_not_called()
    else:
        client.responses.create.assert_awaited_once()


async def test_the_same_lemma_saved_without_forms_keeps_its_forms(session_factory):
    # The flip side of the test above: resubmitting the lemma the note
    # already has leaves nothing stale, so its forms stay.
    meta = {
        "principal_forms": {
            "preesens_1s": "menen",
            "preesens_3s": "menee",
            "imperfekti_3s": "meni",
            "konditionaali_1s": "menisin",
            "imperatiivi_2s": "mene",
            "nut_partisiippi": "mennyt",
            "passiivi": "mennään",
        },
        "forms_source": "fst+llm",
        "forms_verified": True,
    }
    await add_note(session_factory, lemma="mennä", translation_ru="идти", meta=dict(meta))

    async with session_factory() as session:
        await save_lemma(session, "n1", "mennä", None, NOW)

    note = await load(session_factory)
    assert (note.lemma, note.meta) == ("mennä", meta)


async def test_a_pattern_needs_no_forms(session_factory):
    await add_note(
        session_factory,
        lemma="hakea + partitiivi",
        pos=None,
        kind=NoteKind.pattern,
        translation_ru="искать + партитив",
    )
    resolve = AsyncMock()

    await edit_lemma(session_factory, "hakea + elatiivi", resolve=resolve)

    assert (await load(session_factory)).lemma == "hakea + elatiivi"
    resolve.assert_not_awaited()


# --- lemma: clashes --------------------------------------------------------------------


async def test_lemma_edit_refuses_a_clash_with_an_existing_note(session_factory):
    await add_note(session_factory, id="n1", lemma="hakea")
    await add_note(session_factory, id="n2", lemma="mennä", translation_ru="идти")

    assert await edit_lemma(session_factory, "mennä") == "clash"
    assert (await load(session_factory)).lemma == "hakea"


async def test_lemma_edit_refuses_a_clash_within_the_same_deck(session_factory):
    await add_decks(session_factory, "d1")
    await add_note(session_factory, id="n1", lemma="hakea", deck_id="d1")
    await add_note(session_factory, id="n2", lemma="mennä", translation_ru="идти", deck_id="d1")

    assert await edit_lemma(session_factory, "mennä") == "clash"
    assert (await load(session_factory)).lemma == "hakea"


async def test_lemma_edit_allows_the_same_word_in_another_deck(session_factory):
    # /add lets one word live in two decks (03.09.2026) and so does the
    # unique index - an edit must not be the one place that refuses it.
    await add_decks(session_factory, "d1", "d2")
    await add_note(
        session_factory,
        id="n1",
        lemma="puhua",
        translation_ru="говорить",
        example_fi="Puhun suomea.",
        deck_id="d1",
        meta=fst_meta("puhua", "verbi"),
    )
    await add_note(
        session_factory, id="n2", lemma="hakea", deck_id="d2", meta=fst_meta("hakea", "verbi")
    )

    assert await edit_lemma(session_factory, "hakea") != "clash"
    edited, other = await load(session_factory, "n1"), await load(session_factory, "n2")
    assert (edited.lemma, edited.deck_id) == ("hakea", "d1")
    assert (other.lemma, other.deck_id) == ("hakea", "d2")


async def test_lemma_edit_with_a_pos_change_allows_the_word_in_another_deck(session_factory):
    # hakea (verbi) -> talo resolves to substantiivi; talo/substantiivi in
    # another deck is no clash, whichever pos the pre-resolve lookup used.
    await add_decks(session_factory, "d1", "d2")
    await add_note(session_factory, id="n1", deck_id="d1", meta=fst_meta("hakea", "verbi"))
    await add_note(
        session_factory,
        id="n2",
        lemma="talo",
        pos="substantiivi",
        translation_ru="дом",
        deck_id="d2",
        meta=fst_meta("talo", "substantiivi"),
    )

    assert await edit_lemma(session_factory, "talo") != "clash"
    note = await load(session_factory)
    assert (note.lemma, note.pos, note.deck_id) == ("talo", "substantiivi", "d1")


async def test_a_clash_that_appears_during_the_llm_call_keeps_the_old_lemma(session_factory):
    # The race uq_notes_user_deck_lemma_pos exists for, reproduced in the
    # real window: the clash lookup runs before resolve_note_forms, so
    # anything that takes "mennä" while that call is in flight only
    # surfaces at commit.
    await add_note(session_factory)

    async def steal_the_lemma(*args, **kwargs):
        await add_note(session_factory, id="n2", lemma="mennä", translation_ru="идти")
        return ResolvedForms({"preesens_1s": "menen"}, "fst", True), None

    with pytest.raises(DuplicateNoteError):
        await edit_lemma(session_factory, "mennä", resolve=steal_the_lemma)

    assert (await load(session_factory)).lemma == "hakea"  # nothing half-written


async def test_a_clash_under_the_resolved_pos_keeps_the_old_note(session_factory):
    # The pre-resolve clash lookup filters by the OLD pos (verbi) and so
    # misses talo/substantiivi; the corrected pos must still hit the unique
    # index at commit, leaving hakea exactly as it was.
    hakea_meta = fst_meta("hakea", "verbi")
    await add_note(session_factory, meta=dict(hakea_meta))
    await add_note(
        session_factory,
        id="n2",
        lemma="talo",
        pos="substantiivi",
        translation_ru="дом",
        meta=fst_meta("talo", "substantiivi"),
    )

    with pytest.raises(DuplicateNoteError):
        await edit_lemma(session_factory, "talo")

    note = await load(session_factory)
    assert (note.lemma, note.pos, note.meta) == ("hakea", "verbi", hakea_meta)


async def test_save_lemma_of_a_deleted_note_is_none(session_factory):
    async with session_factory() as session:
        assert await save_lemma(session, "gone", "talo", None, NOW) is None


# --- deleting a word -------------------------------------------------------------------


async def _note_with_card_and_review(session_factory) -> str:
    async with session_factory() as session:
        deck = await create_deck(session, OWNER, "Общая")
        await session.commit()
    await add_note(session_factory, lemma="naapuri", pos="substantiivi", deck_id=deck.id)
    async with session_factory() as session:
        session.add(Card(id="card-1", note_id="n1", user_id=OWNER, type=CardType.recognition))
        await session.flush()
        session.add(Review(card_id="card-1", user_id=OWNER, rating=3))
        await session.commit()
    return deck.id


async def _count(session_factory, model) -> int:
    async with session_factory() as session:
        return await session.scalar(select(func.count()).select_from(model))


async def test_delete_note_takes_its_cards_and_reviews(session_factory):
    deck_id = await _note_with_card_and_review(session_factory)

    async with session_factory() as session:
        deleted = await delete_note(session, OWNER, "n1")

    assert (deleted.lemma, deleted.deck_id, deleted.deck_name, deleted.remaining) == (
        "naapuri",
        deck_id,
        "Общая",
        0,
    )
    for model in (Note, Card, Review):
        assert await _count(session_factory, model) == 0
    assert await _count(session_factory, Deck) == 1


async def test_delete_note_of_a_note_in_no_deck(session_factory):
    await add_note(session_factory)

    async with session_factory() as session:
        deleted = await delete_note(session, OWNER, "n1")

    assert (deleted.deck_id, deleted.deck_name, deleted.remaining) == (None, None, 0)


async def test_delete_note_of_a_missing_or_someone_elses_note_is_none(session_factory):
    await add_note(session_factory)

    async with session_factory() as session:
        assert await delete_note(session, OWNER, "does-not-exist") is None
        assert await delete_note(session, STRANGER, "n1") is None

    assert await load(session_factory) is not None


async def test_delete_note_concurrent_double_tap_deletes_only_once(session_factory):
    # Two requests for one genuine double-tap both fetch the note before
    # either commits. Proven with asyncio.gather() on real aiosqlite.
    await _note_with_card_and_review(session_factory)

    async def delete() -> object:
        async with session_factory() as session:
            return await delete_note(session, OWNER, "n1")

    results = await asyncio.gather(delete(), delete())

    assert sorted(result is None for result in results) == [False, True]
    for model in (Note, Card, Review):
        assert await _count(session_factory, model) == 0
