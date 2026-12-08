"""`alembic upgrade head` must build the same schema as Base.metadata.create_all.

Every other test builds its DB with create_all, while production runs the
migrations - so a model change without a matching migration (or a migration
that drifts from the model) passes the whole suite and only shows up on deploy.

What compare_metadata does NOT see on SQLite, and what covers it instead:
- expression-based indexes (it can't reflect them) - test_migrated_indexes_match_models
  compares the raw CREATE INDEX statement of every explicitly created index
  (not the sqlite_autoindex_* behind UNIQUE constraints: those have no DDL,
  and compare_metadata does compare unique constraints);
- CHECK constraints - autogenerate doesn't compare them, and SQLite reflection
  only reports named ones. Name every CheckConstraint
  (CheckConstraint(..., name="ck_...")) and check its migration by hand
  (test_migrations_stairway only checks that each downgrade undoes them);
- VARCHAR length - SQLite ignores it, so String(50) vs String(100) is no diff.
Full table DDL is deliberately not compared: after batch migrations the column
order legitimately differs from create_all.

These tests and fixtures must stay synchronous: alembic/env.py calls
asyncio.run(), which fails inside an already running event loop (async test).
"""

import re
import warnings
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from alembic import command
from kielikaveri.db.folders import BOOKS_NAME
from kielikaveri.db.models import (
    BOOK_KIND,
    TEXT_KIND,
    Base,
    Book,
    BookChapter,
    Card,
    CardState,
    CardStatus,
    CardType,
    ChapterStatus,
    Deck,
    Folder,
    IngestCache,
    LookupCache,
    Note,
    NoteKind,
    Review,
    User,
)
from kielikaveri.translate.worker import _error_text

ALEMBIC_DIR = Path(__file__).parent.parent / "alembic"

CHECK_RE = re.compile(r"\bCHECK\s*\(", re.IGNORECASE)

INDEX_SQL = text(
    "SELECT name, sql FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL ORDER BY name"
)


def _config(path: Path) -> Config:
    # A Config without an ini file: env.py then skips fileConfig(), which would
    # otherwise reset logging for the rest of the test session.
    config = Config()
    config.set_main_option("script_location", str(ALEMBIC_DIR))
    config.set_main_option("sqlalchemy.url", f"sqlite+aiosqlite:///{path}")
    return config


@pytest.fixture
def alembic_config(tmp_path, monkeypatch):
    # env.py lets DATABASE_URL override the URL - never migrate a real DB here.
    monkeypatch.delenv("DATABASE_URL", raising=False)
    return _config(tmp_path / "migrated.db")


@pytest.fixture(scope="module")
def migrated_url(tmp_path_factory):
    """One `upgrade head` for the module's read-only checks."""
    path = tmp_path_factory.mktemp("migrated") / "migrated.db"
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.delenv("DATABASE_URL", raising=False)
        command.upgrade(_config(path), "head")
    return f"sqlite:///{path}"


def _checks(table_sql):
    """The CHECK (...) clauses of a CREATE TABLE statement, whitespace-normalized."""
    checks = []
    for match in CHECK_RE.finditer(table_sql):
        depth, quoted = 0, False
        for end in range(match.end() - 1, len(table_sql)):
            char = table_sql[end]
            if char == "'":
                quoted = not quoted
            elif not quoted and char == "(":
                depth += 1
            elif not quoted and char == ")":
                depth -= 1
                if depth == 0:
                    break
        checks.append(" ".join(table_sql[match.start() : end + 1].split()))
    return sorted(checks)


def _schema(url):
    """Tables (columns, foreign keys, indexes, CHECKs) and raw index DDL of a SQLite DB.

    Not the raw table DDL, and order-independent: a batch rebuild emits
    FOREIGN KEY clauses in an order that varies between runs, and a downgrade
    re-adds a dropped column at the end rather than at its old position.
    """
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            tables = conn.execute(
                text("SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name")
            ).all()
            schema = {
                table: (
                    # (name, type, notnull, dflt_value, pk) - without cid, the position
                    sorted(
                        tuple(col[1:])
                        for col in conn.execute(text(f'PRAGMA table_info("{table}")'))
                    ),
                    # (table, from, to, on_update, on_delete)
                    sorted(
                        tuple(fk[2:7])
                        for fk in conn.execute(text(f'PRAGMA foreign_key_list("{table}")'))
                    ),
                    # (unique, origin, partial, columns) - without the name: UNIQUE
                    # constraints get positional sqlite_autoindex_* names and no DDL
                    sorted(
                        (
                            index.unique,
                            index.origin,
                            index.partial,
                            tuple(
                                col.name
                                for col in conn.execute(text(f'PRAGMA index_info("{index.name}")'))
                            ),
                        )
                        for index in conn.execute(text(f'PRAGMA index_list("{table}")')).all()
                    ),
                    _checks(table_sql),
                )
                for table, table_sql in tables
            }
            schema["indexes"] = conn.execute(INDEX_SQL).all()
            return schema
    finally:
        engine.dispose()


def test_migrations_match_models(migrated_url):
    engine = create_engine(migrated_url)
    try:
        with engine.connect() as conn, warnings.catch_warnings():
            # SQLite can't reflect expression-based indexes, so autogenerate
            # skips every one of them (today: uq_notes_user_deck_lemma_pos).
            # test_migrated_indexes_match_models compares all index DDL raw,
            # expression indexes included, so nothing is lost here.
            warnings.filterwarnings("ignore", message=".*expression-based index")
            context = MigrationContext.configure(
                conn, opts={"compare_type": True, "compare_server_default": True}
            )
            diff = compare_metadata(context, Base.metadata)
    finally:
        engine.dispose()
    assert diff == []


def test_migrated_indexes_match_models(migrated_url, tmp_path):
    reference = create_engine(f"sqlite:///{tmp_path}/create_all.db")
    migrated = create_engine(migrated_url)
    try:
        Base.metadata.create_all(reference)
        with reference.connect() as ref_conn, migrated.connect() as mig_conn:
            assert mig_conn.execute(INDEX_SQL).all() == ref_conn.execute(INDEX_SQL).all()
    finally:
        reference.dispose()
        migrated.dispose()


@pytest.mark.slow
def test_migrations_stairway(alembic_config, tmp_path):
    """Every revision's downgrade() must undo its upgrade() exactly.

    For each revision in order: upgrade to it, downgrade one step - the schema
    must be the previous revision's again (a leftover column can survive the
    re-upgrade unnoticed, batch add_column just rebuilds over it) - then
    upgrade again, which must match the first upgrade. Step by step rather
    than one head -> base -> head round trip: the initial schema's downgrade
    drops whole tables, which would hide an index or column a later downgrade
    left behind.
    """
    url = f"sqlite:///{tmp_path}/migrated.db"
    script = ScriptDirectory.from_config(alembic_config)
    revisions = list(script.walk_revisions("base", "heads"))
    # downgrade "-1" and `previous` below assume one straight line of revisions.
    assert len(script.get_heads()) == 1 and not any(
        rev.is_branch_point or rev.is_merge_point for rev in revisions
    ), "revision history is not linear - this test needs a rework for branches/merges"
    # Base: an empty DB with only the (empty) alembic_version table.
    command.stamp(alembic_config, "base")
    previous = _schema(url)
    for revision in reversed([rev.revision for rev in revisions]):
        command.upgrade(alembic_config, revision)
        upgraded = _schema(url)
        command.downgrade(alembic_config, "-1")
        assert _schema(url) == previous, f"downgrade of {revision}"
        command.upgrade(alembic_config, revision)
        assert _schema(url) == upgraded, f"re-upgrade of {revision}"
        previous = upgraded


# --- a round trip on a database with data, as on the server ---------------------

# Back to dc204c38f9e1 (books and chapters, before decks.chapter_id): five
# downgrades that rebuild decks, chapters and books with batch_alter_table -
# the tables the rest hang off by foreign key (notes -> decks -> chapters ->
# books -> folders) - and two data migrations (8e4c1a7f2d90, 5e1b7c3d9a42)
# that run on real rows on the way up. One step further, dc204c38f9e1's
# downgrade drops books and chapters outright: the round trip would then
# only show those rows gone. The older rebuilds (users, notes, cards) are
# checked by test_migrations_stairway, on an empty database.
ROUND_TRIP_DOWN_TO = "dc204c38f9e1"
T0 = datetime(2026, 11, 20, 8, 0, tzinfo=UTC)


def _seed(session: Session) -> None:
    """One of each row the app writes, at head."""
    session.add_all([User(id=1, created_at=T0), User(id=2, created_at=T0)])
    session.flush()
    session.add(Deck(id="d-general", user_id=1, name="Общая", created_at=T0))
    session.add_all(
        [
            Folder(id="f-books", user_id=1, name=BOOKS_NAME, created_at=T0),
            Folder(id="f-texts", user_id=1, name="Uutiset", created_at=T0),
        ]
    )
    session.flush()
    session.add_all(
        [
            Book(
                id="b-book",
                user_id=1,
                title="Kirja",
                source_lang="ru",
                kind=BOOK_KIND,
                folder_id="f-books",
                source_hash="h1",
                front_matter=["Название"],
                glossary={"Ася": "Asja"},
                style_notes="kirjakieli",
                created_at=T0,
            ),
            Book(
                id="b-text",
                user_id=1,
                title="Uutinen",
                source_lang="fi",
                kind=TEXT_KIND,
                folder_id="f-texts",
                source_hash="h2",
                front_matter=[],
                created_at=T0,
            ),
        ]
    )
    session.flush()
    session.add_all(
        [
            BookChapter(
                id="c-done",
                book_id="b-book",
                number=1,
                part="Часть 1",
                title="Глава 1",
                source_paragraphs=["Он ушёл."],
                fi_paragraphs=["Hän lähti."],
                fst_flags={"lähti": True},
                review_issues=[],
                status=ChapterStatus.done,
                opened_at=T0,
                translated_at=T0,
                calls=3,
                finished_at=T0,
            ),
            BookChapter(
                id="c-failed",
                book_id="b-book",
                number=2,
                title="Глава 2",
                source_paragraphs=["Дом."],
                status=ChapterStatus.failed,
                # What the worker writes: the data migration leaves it be.
                error=_error_text(KeyError("Дом.")),
                calls=1,
                finished_at=T0,
            ),
            BookChapter(
                id="c-text",
                book_id="b-text",
                number=1,
                title="Uutinen",
                source_paragraphs=["Talo on vanha."],
                fi_paragraphs=["Talo on vanha."],
                status=ChapterStatus.done,
            ),
        ]
    )
    session.flush()
    session.add(
        Deck(id="d-chapter", user_id=1, name="Kirja - гл.1", chapter_id="c-done", created_at=T0)
    )
    session.add(
        LookupCache(key="k1", chapter_id="c-done", model="m", result={"a": 1}, created_at=T0)
    )
    session.add(
        IngestCache(
            text_hash="t1",
            model="m",
            candidates=[{"lemma": "talo"}],
            reply_ru="Ок.",
            needs_clarification=False,
            created_at=T0,
        )
    )
    session.flush()
    session.add_all(
        [
            Note(
                id="n-word",
                user_id=1,
                lemma="talo",
                pos="substantiivi",
                translation_ru="дом",
                example_fi="Talo on vanha.",
                example_ru="Дом старый.",
                kind=NoteKind.word,
                deck_id="d-chapter",
                meta={
                    "principal_forms": {"genetiivi": "talon", "partitiivi": "taloa"},
                    "forms_source": "fst",
                    "forms_verified": True,
                    "origin": "text",
                },
                created_at=T0,
            ),
            Note(
                id="n-pattern",
                user_id=1,
                lemma="hakea + partitiivi",
                pos=None,
                translation_ru="искать что-то",
                example_fi="Haen töitä.",
                example_ru="Я ищу работу.",
                kind=NoteKind.pattern,
                deck_id="d-general",
                meta={"origin": "text"},
                created_at=T0,
            ),
        ]
    )
    session.flush()
    card = {"note_id": "n-word", "user_id": 1, "due": T0}
    session.add_all(
        [
            Card(
                id="k-rec",
                type=CardType.recognition,
                state=CardState.review,
                stability=3.5,
                difficulty=5.1,
                reps=2,
                **card,
            ),
            Card(id="k-prod", type=CardType.production, reps=1, step=1, **card),
            Card(
                id="k-gen",
                type=CardType.inflection,
                form="genetiivi",
                status=CardStatus.introduced,
                introduced_at=T0,
                **card,
            ),
            Card(
                id="k-part",
                type=CardType.inflection,
                form="partitiivi",
                status=CardStatus.not_introduced,
                **card,
            ),
            Card(id="k-pat", note_id="n-pattern", user_id=1, type=CardType.recognition, due=T0),
        ]
    )
    session.flush()
    session.add_all(
        [
            Review(id=1, card_id="k-rec", user_id=1, rating=3, reviewed_at=T0),
            Review(id=2, card_id="k-rec", user_id=1, rating=4, reviewed_at=T0),
            Review(id=3, card_id="k-prod", user_id=1, rating=1, reviewed_at=T0),
        ]
    )
    session.commit()


def _snapshot(url: str) -> dict[str, list[dict]]:
    """Every row of every table but alembic_version, ordered by primary key."""
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            tables = conn.execute(
                text(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                    " AND name NOT LIKE 'sqlite_%' AND name != 'alembic_version'"
                )
            ).scalars()
            snapshot = {}
            for table in tables:
                columns = conn.execute(text(f'PRAGMA table_info("{table}")')).all()
                pk = ", ".join(c[1] for c in sorted(columns, key=lambda c: c[5]) if c[5])
                rows = conn.execute(text(f'SELECT * FROM "{table}" ORDER BY {pk}')).mappings()
                snapshot[table] = [dict(row) for row in rows]
            return snapshot
    finally:
        engine.dispose()


def _comparable(snapshot: dict[str, list[dict]]) -> dict[str, list]:
    """Folder ids are new uuids after 5e1b7c3d9a42's upgrade: a book points
    at its folder by name here, a folder is (user, name, deck)."""
    names = {f["id"]: f["name"] for f in snapshot["folders"]}
    return {
        **snapshot,
        "books": [{**b, "folder_id": names.get(b["folder_id"])} for b in snapshot["books"]],
        "folders": sorted((f["user_id"], f["name"], f["deck_id"]) for f in snapshot["folders"]),
    }


def _lost_by_design(snapshot: dict[str, list]) -> dict[str, list]:
    """What the downgrades to ROUND_TRIP_DOWN_TO drop, as the re-upgrade
    leaves it: decks.chapter_id (4d8e2f6a1c37) and chapters.calls and
    finished_at (6b3d9e2f4a17) are NULL, lookup_cache (3f9a6c2e8b15) is
    empty; of the folders (5e1b7c3d9a42) only "📚 Книги" comes back, one per
    user with books, holding them - a text is in no folder (the app shows it
    in "📥 Входящие")."""
    return {
        **snapshot,
        "decks": [{**d, "chapter_id": None} for d in snapshot["decks"]],
        "chapters": [{**c, "calls": None, "finished_at": None} for c in snapshot["chapters"]],
        "lookup_cache": [],
        "books": [
            {**b, "folder_id": BOOKS_NAME if b["kind"] == BOOK_KIND else None}
            for b in snapshot["books"]
        ],
        "folders": sorted(
            {(b["user_id"], BOOKS_NAME, None) for b in snapshot["books"] if b["kind"] == BOOK_KIND}
        ),
    }


@pytest.mark.slow
def test_a_round_trip_with_data_keeps_every_row(alembic_config, tmp_path):
    """head -> ROUND_TRIP_DOWN_TO -> head on a database with one of each row
    the app writes: every row survives the batch rebuilds, except what those
    downgrades drop by design, and no foreign key dangles (env.py migrates
    with foreign keys off, so a rebuild could leave one)."""
    url = f"sqlite:///{tmp_path}/migrated.db"
    command.upgrade(alembic_config, "head")
    engine = create_engine(url)
    try:
        with Session(engine) as session:
            _seed(session)
    finally:
        engine.dispose()
    before = _snapshot(url)
    # Guards the guard: every table has rows, so none passes by being empty.
    assert [table for table, rows in before.items() if not rows] == []

    command.downgrade(alembic_config, ROUND_TRIP_DOWN_TO)
    command.upgrade(alembic_config, "head")

    assert _comparable(_snapshot(url)) == _lost_by_design(_comparable(before))
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("PRAGMA foreign_key_check")).all() == []
    finally:
        engine.dispose()
