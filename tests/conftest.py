import re
import shutil
from pathlib import Path

import pytest
from sqlalchemy import create_engine, delete
from sqlalchemy.dialects.sqlite import insert

from kielikaveri.db.engine import make_engine, make_session_factory
from kielikaveri.db.models import Base, Book, BookChapter, User
from kielikaveri.reader import app as reader_app
from kielikaveri.reader.warmup import Warmup


class _NoWarmup(Warmup):
    def maybe_start(self, client, model):
        return None


@pytest.fixture(autouse=True)
def _no_network_warmup(monkeypatch):
    """make_app's warm-up would call the real OpenAI (models.retrieve) in the
    background whenever a test opens a chapter. Tests that check the warm-up
    put their own Warmup into the app (tests/test_reader_speed.py)."""
    monkeypatch.setattr(reader_app, "Warmup", _NoWarmup)


@pytest.fixture(scope="session")
def db_template(tmp_path_factory) -> Path:
    """An empty database with every table, built once per test session.

    `Base.metadata.create_all` on a file costs 0.2-0.4 s on WSL's disk and
    used to run in every test; a copy of this file costs ~10 ms. The template
    stays in rollback-journal mode, so a plain file copy is a whole database;
    make_engine turns WAL and foreign keys on when the copy is first opened.
    """
    path = tmp_path_factory.mktemp("db-template") / "template.db"
    engine = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(engine)
    engine.dispose()
    return path


def copy_db(template: Path, path: Path) -> str:
    """A fresh database at `path` (a copy of the template), as an aiosqlite URL."""
    shutil.copyfile(template, path)
    return f"sqlite+aiosqlite:///{path}"


@pytest.fixture
def db_url(db_template, tmp_path) -> str:
    """A fresh file database of the test's own: still a real file with WAL,
    so the race tests keep several real connections."""
    return copy_db(db_template, tmp_path / "test.db")


@pytest.fixture
async def session_factory(db_url):
    """The common database: every table, users 1 and 2 (PRAGMA foreign_keys
    is on, so rows pointing at a user need the user). A test file needing
    other users or none defines its own fixture on top of `db_url`."""
    engine = make_engine(db_url)
    factory = make_session_factory(engine)
    await add_users(factory, 1, 2)
    yield factory
    await engine.dispose()


def log_fields(message: str) -> dict[str, str]:
    """Parse an `event=x key=val key2=val2` log message into a dict, event
    included under the "event" key - shared by every test asserting on the
    application's structured log lines instead of matching full strings.
    """
    return dict(re.findall(r"(\S+?)=(\S+)", message))


async def add_users(session_factory, *user_ids: int) -> None:
    """The `users` rows a test's decks, notes, cards and books point at.

    PRAGMA foreign_keys is on (db/engine.py), so those rows can't be saved
    without them. In the running bot WhitelistMiddleware creates the row on
    a user's first update; a test that calls a handler or a db function
    directly has to do it itself. Rows already there are left alone.
    """
    async with session_factory() as session:
        for user_id in user_ids:
            await session.execute(insert(User).values(id=user_id).on_conflict_do_nothing())
        await session.commit()


async def delete_book(session, book_id: str) -> None:
    """Removes a book outright, whatever its chapters' statuses - the tests'
    way to make a book vanish mid-translation. The bot itself only deletes
    an unstarted book (db.books.delete_unstarted_book)."""
    await session.execute(delete(BookChapter).where(BookChapter.book_id == book_id))
    await session.execute(delete(Book).where(Book.id == book_id))
