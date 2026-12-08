"""/api/learn/* (plan 2026-11-20-kirjakaveri-reader, "П5", У1): review
sessions in the Mini App, the queue kept on the server. OpenAI is a fake."""

# The database fixture comes from test_reader_lookup; tests naming it as a
# parameter "redefine" the import for ruff.

import asyncio
import logging
from datetime import UTC, datetime, timedelta

import pytest
from aiohttp.test_utils import TestClient, TestServer
from conftest import log_fields
from reader_helpers import build_app
from sqlalchemy import delete, select, text
from test_reader import OWNER, STRANGER, header
from test_reader_lookup import lookup_openai
from test_reader_tts import WAV, FakeTTS

from kielikaveri.db.models import Card, CardState, CardType, Deck, Note, NoteKind, Review
from kielikaveri.learn_core import EMPTY_DECK_TEXT, EMPTY_TEXT
from kielikaveri.reader.app import LEARN_SESSIONS

NOW = datetime.now(UTC)
PAST = NOW - timedelta(days=1)


@pytest.fixture
def tts():
    return FakeTTS()


@pytest.fixture
async def make_client(session_factory, tts, tmp_path):
    clients = []

    async def make(**overrides):
        client = TestClient(
            TestServer(
                build_app(
                    session_factory,
                    tmp_path,
                    client=lookup_openai(),
                    tts=tts,
                    whitelist=f"{OWNER},{STRANGER}",
                    **overrides,
                )
            )
        )
        await client.start_server()
        clients.append(client)
        return client

    yield make
    for client in clients:
        await client.close()


@pytest.fixture
async def client(make_client):
    return await make_client()


async def add_deck(session_factory, user_id=OWNER, name="Общая") -> str:
    async with session_factory() as session:
        deck = Deck(user_id=user_id, name=name)
        session.add(deck)
        await session.commit()
        return deck.id


async def add_note(
    session_factory, deck_id, note_id, user_id=OWNER, lemma=None, meta=None, created_at=None
) -> str:
    lemma = lemma or f"sana{note_id}"
    async with session_factory() as session:
        session.add(
            Note(
                id=note_id,
                user_id=user_id,
                deck_id=deck_id,
                lemma=lemma,
                translation_ru=f"слово-{note_id}",
                example_fi=f"Tämä on {lemma} lause.",
                example_ru=f"Это предложение {note_id}.",
                kind=NoteKind.word,
                meta=meta or {},
                created_at=created_at or NOW - timedelta(days=30),
            )
        )
        await session.commit()
    return note_id


async def add_card(session_factory, card_id, note_id, user_id=OWNER, **columns) -> str:
    columns = {"type": CardType.recognition, "due": PAST, **columns}
    async with session_factory() as session:
        session.add(Card(id=card_id, note_id=note_id, user_id=user_id, **columns))
        await session.commit()
    return card_id


async def add_words(session_factory, count, deck_id=None, user_id=OWNER, **columns) -> list[str]:
    """`count` notes with one recognition card each, in queue order."""
    deck_id = deck_id or await add_deck(session_factory, user_id)
    ids = []
    for i in range(count):
        note = await add_note(
            session_factory,
            deck_id,
            f"{user_id}-n{i}",
            user_id=user_id,
            created_at=NOW - timedelta(days=30 - i),
        )
        ids.append(await add_card(session_factory, f"{user_id}-c{i}", note, user_id, **columns))
    return ids


async def post(client, path, payload, **header_kwargs):
    return await client.post(f"/api/learn/{path}", json=payload, headers=header(**header_kwargs))


async def start(client, side="mix", deck_id=None, **header_kwargs) -> dict:
    r = await post(client, "start", {"deck_id": deck_id, "side": side}, **header_kwargs)
    assert r.status == 200
    return await r.json()


async def rate(client, session, card_id, rating=3):
    return await post(client, "review", {"session": session, "card_id": card_id, "rating": rating})


async def review_rows(session_factory) -> list[Review]:
    async with session_factory() as session:
        return list((await session.scalars(select(Review))).all())


async def raw_srs(session_factory, card_id) -> tuple:
    """The card's SRS columns exactly as SQLite stores them."""
    async with session_factory() as session:
        row = await session.execute(
            text(
                "SELECT state, due, stability, difficulty, reps, lapses, step "
                "FROM cards WHERE id = :id"
            ),
            {"id": card_id},
        )
        return tuple(row.one())


# --- decks -------------------------------------------------------------------------


async def test_decks_lists_the_users_decks_only(client, session_factory):
    first = await add_deck(session_factory, name="Общая")
    second = await add_deck(session_factory, name="Kirja - гл.1")
    await add_deck(session_factory, user_id=STRANGER, name="Чужая")

    r = await client.get("/api/learn/decks", headers=header())

    assert r.status == 200
    assert r.headers["Cache-Control"] == "no-store"
    assert await r.json() == {
        "decks": [{"id": first, "name": "Общая"}, {"id": second, "name": "Kirja - гл.1"}]
    }


# --- start ---------------------------------------------------------------------------


async def test_start_gives_the_first_card(client, session_factory):
    ids = await add_words(session_factory, 2)

    body = await start(client)

    assert body["state"] == "card"
    assert isinstance(body["session"], str) and body["session"]
    assert body["progress"] == {"done": 0, "total": 2}
    assert body["can_undo"] is False
    assert body["card"] == {
        "id": ids[0],
        "type": "recognition",
        "lemma": "sana1-n0",
        "translation_ru": "слово-1-n0",
        "example_fi": "Tämä on sana1-n0 lause.",
        "example_ru": "Это предложение 1-n0.",
        "kind": "word",
        "phrase_span": None,
        "words": [],
        "note_ru": "",
        "is_idiom": None,
    }


@pytest.mark.parametrize("in_a_deck", [False, True])
async def test_start_with_nothing_due_is_empty(client, session_factory, in_a_deck):
    """The texts by side and deck - test_learn_core::test_an_empty_session_*."""
    deck = await add_deck(session_factory) if in_a_deck else None

    body = await start(client, deck_id=deck)

    assert body == {"state": "empty", "text": EMPTY_DECK_TEXT if in_a_deck else EMPTY_TEXT}


async def test_someone_elses_deck_is_404(client, session_factory):
    stranger_deck = await add_deck(session_factory, user_id=STRANGER)
    await add_words(session_factory, 1, deck_id=stranger_deck, user_id=STRANGER)

    r = await post(client, "start", {"deck_id": stranger_deck, "side": "mix"})
    assert r.status == 404
    r = await post(client, "start", {"deck_id": "no-such-deck", "side": "mix"})
    assert r.status == 404


@pytest.mark.parametrize(
    ("path", "payload", "status"),
    [
        ("start", b"{not json", 400),
        ("start", [], 400),
        ("start", {"deck_id": None, "side": "en"}, 400),
        ("start", {"deck_id": 5, "side": "mix"}, 400),
        ("start", b'{"side": "' + b"m" * 64 * 1024 + b'"}', 413),
        ("review", {"card_id": "c", "rating": 3}, 400),  # no session
        ("debt", {"session": "s", "action": "skip"}, 400),
    ],
    ids=["unparsable", "not-an-object", "side", "deck-id", "huge", "no-session", "action"],
)
async def test_bad_body_is_refused(client, path, payload, status):
    if isinstance(payload, bytes):
        r = await client.post(f"/api/learn/{path}", data=payload, headers=header())
    else:
        r = await post(client, path, payload)
    assert r.status == status


# --- review --------------------------------------------------------------------------


async def test_review_records_and_moves_on(client, session_factory):
    ids = await add_words(session_factory, 2)
    session = (await start(client))["session"]

    r = await rate(client, session, ids[0], 3)

    assert r.status == 200
    body = await r.json()
    assert body["state"] == "card"
    assert body["card"]["id"] == ids[1]
    assert body["progress"] == {"done": 1, "total": 2}
    assert body["can_undo"] is True
    assert "session" not in body
    [row] = await review_rows(session_factory)
    assert (row.card_id, row.user_id, row.rating) == (ids[0], OWNER, 3)
    async with session_factory() as db:
        assert (await db.get(Card, ids[0])).reps == 1


async def test_the_last_review_ends_the_session(client, session_factory):
    [card] = await add_words(session_factory, 1)
    session = (await start(client))["session"]

    body = await (await rate(client, session, card, 4)).json()

    assert body == {
        "state": "end",
        "reviewed": 1,
        "remaining": 0,
        "text": "Сессия окончена: 1 карточек пройдено - всё на сегодня!",
        "can_undo": True,
    }


@pytest.mark.parametrize("rating", [5, "3", True])
async def test_rating_outside_1_to_4_is_400(client, session_factory, rating):
    [card] = await add_words(session_factory, 1)
    session = (await start(client))["session"]

    assert (await rate(client, session, card, rating)).status == 400
    assert await review_rows(session_factory) == []


async def test_two_parallel_reviews_record_one(client, session_factory):
    ids = await add_words(session_factory, 2)
    session = (await start(client))["session"]

    first, second = await asyncio.gather(
        rate(client, session, ids[0], 3), rate(client, session, ids[0], 3)
    )

    assert sorted([first.status, second.status]) == [200, 409]
    stale = await (first if first.status == 409 else second).json()
    assert stale["reason"] == "stale"
    assert stale["card"]["id"] == ids[1]
    assert len(await review_rows(session_factory)) == 1


async def test_a_card_not_at_the_head_is_stale_and_writes_nothing(client, session_factory):
    ids = await add_words(session_factory, 3)
    session = (await start(client))["session"]
    before = await raw_srs(session_factory, ids[1])

    r = await rate(client, session, ids[1], 3)

    assert r.status == 409
    assert await r.json() == {
        "reason": "stale",
        "state": "card",
        "card": (await start_card_json(session_factory, ids[0])),
        "progress": {"done": 0, "total": 3},
        "can_undo": False,
    }
    assert await review_rows(session_factory) == []
    assert await raw_srs(session_factory, ids[1]) == before


async def start_card_json(session_factory, card_id) -> dict:
    async with session_factory() as db:
        card = await db.get(Card, card_id)
        note = await db.get(Note, card.note_id)
    return {
        "id": card.id,
        "type": "recognition",
        "lemma": note.lemma,
        "translation_ru": note.translation_ru,
        "example_fi": note.example_fi,
        "example_ru": note.example_ru,
        "kind": "word",
        "phrase_span": None,
        "words": [],
        "note_ru": "",
        "is_idiom": None,
    }


async def test_after_the_end_a_review_is_stale_with_the_end(client, session_factory):
    [card] = await add_words(session_factory, 1)
    session = (await start(client))["session"]
    await rate(client, session, card)

    r = await rate(client, session, card)

    assert r.status == 409
    body = await r.json()
    assert (body["reason"], body["state"], body["can_undo"]) == ("stale", "end", True)
    assert len(await review_rows(session_factory)) == 1


async def test_a_replaced_session_is_gone(client, session_factory):
    ids = await add_words(session_factory, 2)
    old = (await start(client))["session"]
    new = (await start(client))["session"]
    assert old != new

    for path, payload in [
        ("review", {"session": "no-such-session", "card_id": ids[0], "rating": 3}),
        ("review", {"session": old, "card_id": ids[0], "rating": 3}),
        ("undo", {"session": old}),
        ("debt", {"session": old, "action": "batch"}),
        ("tts", {"session": old, "card_id": ids[0]}),
    ]:
        r = await post(client, path, payload)
        assert r.status == 409, path
        assert await r.json() == {"reason": "session_gone"}
    assert await review_rows(session_factory) == []
    assert (await rate(client, new, ids[0])).status == 200


async def test_an_empty_start_ends_the_old_session(client, session_factory):
    [card] = await add_words(session_factory, 1)
    old = (await start(client))["session"]
    empty_deck = await add_deck(session_factory, name="Tyhjä")
    assert (await start(client, side="ru", deck_id=empty_deck))["state"] == "empty"
    assert await (await rate(client, old, card)).json() == {"reason": "session_gone"}


async def test_someone_elses_session_is_not_yours(client, session_factory):
    await add_words(session_factory, 1)
    stranger_cards = await add_words(session_factory, 1, user_id=STRANGER)
    mine = (await start(client))["session"]

    r = await post(
        client, "review", {"session": mine, "card_id": stranger_cards[0], "rating": 3}, user_id=2
    )
    assert await r.json() == {"reason": "session_gone"}


async def test_someone_elses_card_is_404(client, session_factory):
    await add_words(session_factory, 1)
    [stranger_card] = await add_words(session_factory, 1, user_id=STRANGER)
    session = (await start(client))["session"]

    assert (await rate(client, session, stranger_card)).status == 404
    assert (await rate(client, session, "no-such-card")).status == 404
    r = await post(client, "tts", {"session": session, "card_id": stranger_card})
    assert r.status == 404
    assert await review_rows(session_factory) == []


async def test_the_minutes_limit_ends_the_session_after_a_review(client, session_factory):
    ids = await add_words(session_factory, 3)
    session = (await start(client))["session"]
    live = client.server.app[LEARN_SESSIONS][OWNER]
    live.started_at -= timedelta(minutes=11)

    body = await (await rate(client, session, ids[0])).json()

    assert body["state"] == "end"
    assert (body["reviewed"], body["remaining"]) == (1, 2)
    assert body["text"].startswith("Сессия окончена: 1 карточек пройдено, осталось 2")
    assert (await rate(client, session, ids[1])).status == 409
    assert len(await review_rows(session_factory)) == 1


async def test_a_card_deleted_mid_session_is_skipped(client, session_factory, caplog):
    caplog.set_level(logging.INFO)
    ids = await add_words(session_factory, 3)
    session = (await start(client))["session"]
    async with session_factory() as db:
        await db.execute(delete(Card).where(Card.id.in_([ids[0], ids[1]])))
        await db.commit()

    r = await rate(client, session, ids[0])

    assert r.status == 200
    body = await r.json()
    assert body["card"]["id"] == ids[2]
    assert body["progress"] == {"done": 0, "total": 1}
    assert await review_rows(session_factory) == []
    # Logged as the reader's skip, not the bot's.
    skipped = [
        log_fields(r.getMessage()) for r in caplog.records if "learn.skip_deleted" in r.getMessage()
    ]
    assert {f["card_id"] for f in skipped} == {ids[0], ids[1]}
    assert all(f["source"] == "reader" for f in skipped)


async def test_a_deleted_last_card_ends_the_session(client, session_factory):
    ids = await add_words(session_factory, 2)
    session = (await start(client))["session"]
    await rate(client, session, ids[0])
    async with session_factory() as db:
        await db.execute(delete(Card).where(Card.id == ids[1]))
        await db.commit()

    # Re-read as stale (e.g. a double tap of the previous card).
    r = await rate(client, session, ids[0])
    body = await r.json()
    assert (r.status, body["state"], body["reviewed"], body["remaining"]) == (409, "end", 1, 0)


# --- undo ----------------------------------------------------------------------------


async def test_undo_restores_the_card_and_deletes_the_review(client, session_factory):
    ids = await add_words(session_factory, 2)
    # A card with a history, so every column has a value to restore.
    async with session_factory() as db:
        card = await db.get(Card, ids[0])
        card.state = CardState.review
        card.stability = 4.123456789
        card.difficulty = 6.5
        card.reps = 5
        card.lapses = 1
        card.step = None
        db.add(Review(card_id=card.id, user_id=OWNER, rating=3, reviewed_at=PAST - timedelta(5)))
        await db.commit()
    # Finnish: its stability has opened a production card, left out here.
    session = (await start(client, side="fi"))["session"]
    before = await raw_srs(session_factory, ids[0])

    await rate(client, session, ids[0], 1)
    assert await raw_srs(session_factory, ids[0]) != before
    r = await post(client, "undo", {"session": session})

    assert r.status == 200
    assert await r.json() == {
        "state": "card",
        "card": await start_card_json(session_factory, ids[0]),
        "progress": {"done": 0, "total": 2},
        "can_undo": False,
    }
    assert await raw_srs(session_factory, ids[0]) == before
    [old] = await review_rows(session_factory)
    assert old.reviewed_at < NOW
    # The card is the head again: it can be rated anew.
    body = await (await rate(client, session, ids[0], 3)).json()
    assert body["card"]["id"] == ids[1]


async def test_only_the_last_rating_can_be_undone(client, session_factory):
    ids = await add_words(session_factory, 3)
    session = (await start(client))["session"]
    r = await post(client, "undo", {"session": session})
    assert (r.status, await r.json()) == (409, {"reason": "nothing_to_undo"})

    await rate(client, session, ids[0])
    await rate(client, session, ids[1])
    assert (await post(client, "undo", {"session": session})).status == 200
    r = await post(client, "undo", {"session": session})
    assert (r.status, await r.json()) == (409, {"reason": "nothing_to_undo"})
    assert [row.card_id for row in await review_rows(session_factory)] == [ids[0]]


async def test_undo_from_the_end_screen(client, session_factory):
    [card] = await add_words(session_factory, 1)
    session = (await start(client))["session"]
    assert (await (await rate(client, session, card)).json())["state"] == "end"

    body = await (await post(client, "undo", {"session": session})).json()

    assert (body["state"], body["card"]["id"], body["can_undo"]) == ("card", card, False)
    assert body["progress"] == {"done": 0, "total": 1}
    assert await review_rows(session_factory) == []
    assert (await rate(client, session, card)).status == 200


# --- debt ----------------------------------------------------------------------------


async def overdue_words(session_factory, count) -> list[str]:
    ids = await add_words(
        session_factory, count, state=CardState.review, stability=5.0, difficulty=5.0, reps=2
    )
    return ids


async def test_a_big_debt_asks_first(make_client, session_factory):
    await overdue_words(session_factory, 3)
    client = await make_client(debt_threshold=2, session_max_cards=1, debt_postpone_days=7)

    body = await start(client)

    assert body == {
        "state": "debt",
        "session": body["session"],
        "overdue": 3,
        "max_cards": 1,
        "postpone_days": 7,
    }


async def test_debt_batch_studies_as_usual(make_client, session_factory):
    ids = await overdue_words(session_factory, 3)
    client = await make_client(debt_threshold=2, session_max_cards=2)
    session = (await start(client))["session"]

    r = await post(client, "debt", {"session": session, "action": "batch"})

    body = await r.json()
    assert r.status == 200
    assert body["state"] == "card"
    assert body["session"] == session
    assert body["card"]["id"] == ids[0]
    assert body["progress"] == {"done": 0, "total": 2}
    assert body["can_undo"] is False
    async with session_factory() as db:
        dues = [(await db.get(Card, i)).due for i in ids]
    assert all(due < NOW for due in dues)


async def test_debt_defer_keeps_to_the_chosen_deck_and_side(make_client, session_factory):
    # The deck and the side travel from the start to the debt answer in the
    # session only: a defer must not postpone what this session doesn't show.
    srs = {"state": CardState.review, "stability": 5.0, "difficulty": 5.0, "reps": 2}
    other_deck = await add_deck(session_factory, name="Muu")
    elsewhere = await add_words(session_factory, 3, deck_id=other_deck, **srs)
    deck = await add_deck(session_factory, name="Kirja")
    finnish, russian = [], []
    for i in range(3):
        note = await add_note(
            session_factory, deck, f"d{i}", created_at=NOW - timedelta(days=20 - i)
        )
        due = PAST - timedelta(hours=3 - i)
        finnish.append(await add_card(session_factory, f"fi{i}", note, due=due, **srs))
        russian.append(
            await add_card(
                session_factory, f"ru{i}", note, type=CardType.production, due=due, **srs
            )
        )
    client = await make_client(debt_threshold=2, session_max_cards=1, debt_postpone_days=7)
    body = await start(client, side="ru", deck_id=deck)
    assert (body["state"], body["overdue"]) == ("debt", 3)

    r = await post(client, "debt", {"session": body["session"], "action": "defer"})

    # The session goes on with what is left: max_cards of the chosen side.
    deferred = await r.json()
    assert (deferred["state"], deferred["card"]["id"]) == ("card", russian[0])
    assert deferred["progress"] == {"done": 0, "total": 1}

    async with session_factory() as db:
        dues = {i: (await db.get(Card, i)).due for i in [*elsewhere, *finnish, *russian]}
    assert [i for i, due in dues.items() if due > NOW] == russian[1:]


async def test_a_debt_answer_and_a_review_out_of_turn_are_stale(make_client, session_factory):
    ids = await overdue_words(session_factory, 3)
    client = await make_client(debt_threshold=2, session_max_cards=1)
    session = (await start(client))["session"]

    # A review while the debt question is open.
    r = await rate(client, session, ids[0])
    body = await r.json()
    assert (r.status, body["reason"], body["state"]) == (409, "stale", "debt")
    assert await review_rows(session_factory) == []

    # A second answer to it.
    await post(client, "debt", {"session": session, "action": "batch"})

    r = await post(client, "debt", {"session": session, "action": "defer"})

    body = await r.json()
    assert (r.status, body["reason"], body["card"]["id"]) == (409, "stale", ids[0])
    async with session_factory() as db:
        dues = [(await db.get(Card, i)).due for i in ids]
    assert all(due < NOW for due in dues)


# --- tts -----------------------------------------------------------------------------


async def test_tts_speaks_the_example(client, session_factory, tts):
    [card] = await add_words(session_factory, 1)
    session = (await start(client))["session"]

    r = await post(client, "tts", {"session": session, "card_id": card})

    assert r.status == 200
    assert r.content_type == "audio/wav"
    assert await r.read() == WAV
    assert [call["input"] for call in tts.calls] == ["Tämä on sana1-n0 lause."]
    # Cached: the second time costs nothing.
    await post(client, "tts", {"session": session, "card_id": card})
    assert len(tts.calls) == 1


# --- logs ----------------------------------------------------------------------------


async def test_logs_carry_ids_and_never_card_text(make_client, session_factory, caplog):
    caplog.set_level(logging.DEBUG)
    # aiosqlite at DEBUG prints SQL parameters; production keeps it at INFO.
    logging.getLogger("aiosqlite").setLevel(logging.INFO)
    ids = await overdue_words(session_factory, 3)
    client = await make_client(debt_threshold=2, session_max_cards=2)
    session = (await start(client))["session"]
    await post(client, "debt", {"session": session, "action": "batch"})
    await rate(client, session, ids[0])
    await rate(client, session, ids[0])  # stale
    await post(client, "undo", {"session": session})
    await post(client, "tts", {"session": session, "card_id": ids[0]})
    await rate(client, session, ids[0])
    await rate(client, session, ids[1])

    async with session_factory() as db:
        notes = (await db.scalars(select(Note))).all()
    texts = [t for n in notes for t in (n.lemma, n.translation_ru, n.example_fi, n.example_ru)]
    messages = [r.getMessage() for r in caplog.records]
    for message in messages:
        for piece in texts:
            assert piece not in message
    events = [log_fields(m) for m in messages]
    learn_events = {f["event"] for f in events if f.get("source") == "reader"}
    assert {
        "learn.debt_prompt",
        "learn.debt_choice",
        "learn.session_start",
        "learn.review",
        "learn.stale",
        "learn.undo",
        "learn.session_end",
    } <= learn_events
    undo = next(f for f in events if f.get("event") == "learn.undo")
    assert undo["card_id"] == ids[0]


async def test_an_empty_start_is_logged_without_card_text(client, session_factory, caplog):
    caplog.set_level(logging.DEBUG)
    logging.getLogger("aiosqlite").setLevel(logging.INFO)
    deck = await add_deck(session_factory)
    # Words exist, so their text could leak - none of them is due yet.
    later = NOW + timedelta(days=3)
    for i, card in enumerate(await add_words(session_factory, 2, deck_id=deck, due=later)):
        async with session_factory() as db:
            note_id = (await db.get(Card, card)).note_id
        await add_card(session_factory, f"prod{i}", note_id, type=CardType.production, due=later)

    assert (await start(client, side="ru", deck_id=deck))["state"] == "empty"

    async with session_factory() as db:
        notes = (await db.scalars(select(Note))).all()
    texts = [t for n in notes for t in (n.lemma, n.translation_ru, n.example_fi, n.example_ru)]
    messages = [r.getMessage() for r in caplog.records]
    for message in messages:
        for piece in texts:
            assert piece not in message
    [empty] = [f for f in map(log_fields, messages) if f.get("event") == "learn.session_empty"]
    assert empty == {
        "event": "learn.session_empty",
        "deck_id": deck,
        "side": "ru",
        "source": "reader",
    }
