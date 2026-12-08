"""Hardening of the reader's web side (plan 2026-11-20-kirjakaveri-reader,
review of Л0-П2, "Мелочи" М1, М2, М3, М18): an empty BOT_TOKEN, the list of
public routes (/favicon.ico among them), security headers. initData edge
cases (auth_date from the future, an empty token) - tests/test_reader.py."""

import asyncio
import logging
from unittest.mock import MagicMock

import pytest
from aiohttp.test_utils import TestClient, TestServer
from bot_helpers import make_settings
from conftest import copy_db
from sqlalchemy import select, update
from test_reader import BOOK_TEXT, FI, OWNER, TOKEN, header, init_data

from kielikaveri.db.books import store_book
from kielikaveri.db.engine import make_engine, make_session_factory
from kielikaveri.db.models import BookChapter, ChapterStatus, User
from kielikaveri.reader.app import CONTENT_SECURITY_POLICY, STATIC_DIR, make_app
from kielikaveri.translate.chapters import split_book

TITLE = "Salainen kirja"


@pytest.fixture
async def factory(db_template, tmp_path):
    engine = make_engine(copy_db(db_template, tmp_path / "test.db"))
    yield make_session_factory(engine)
    await engine.dispose()


@pytest.fixture
async def chapter_id(factory):
    """OWNER's book with chapter 1 translated; the User row exists."""
    async with factory() as session:
        session.add(User(id=OWNER))
        await session.flush()
        book = await store_book(session, OWNER, TITLE, BOOK_TEXT, split_book(BOOK_TEXT))
        await session.execute(
            update(BookChapter)
            .where(BookChapter.book_id == book.id, BookChapter.number == 1)
            .values(status=ChapterStatus.done, fi_paragraphs=FI)
        )
        await session.commit()
        return await session.scalar(
            select(BookChapter.id).where(BookChapter.book_id == book.id, BookChapter.number == 1)
        )


@pytest.fixture
async def client(factory, chapter_id):
    settings = make_settings(bot_token=TOKEN, whitelist_user_ids=str(OWNER))
    async with TestClient(TestServer(make_app(factory, settings, MagicMock()))) as client:
        yield client


async def raw_get(client, path: str, authorization: str | None = None) -> tuple[int, str]:
    """GET with the request target sent byte for byte: aiohttp's client
    would normalize dot segments before they ever reach the server."""
    reader, writer = await asyncio.open_connection(client.host, client.port)
    lines = [f"GET {path} HTTP/1.1", f"Host: {client.host}", "Connection: close"]
    if authorization:
        lines.append(f"Authorization: {authorization}")
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode())
    await writer.drain()
    raw = await reader.read()
    writer.close()
    await writer.wait_closed()
    status_line, _, rest = raw.decode(errors="replace").partition("\r\n")
    return int(status_line.split()[1]), rest


# --- М1: empty BOT_TOKEN -----------------------------------------------------------


def test_make_app_refuses_an_empty_bot_token(factory):
    with pytest.raises(ValueError, match="BOT_TOKEN"):
        make_app(factory, make_settings(bot_token=""), MagicMock())


# --- М2: explicit public routes ----------------------------------------------------


def assert_security_headers(response):
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["Referrer-Policy"] == "no-referrer"
    assert response.headers["Content-Security-Policy"] == CONTENT_SECURITY_POLICY
    assert "aiohttp" not in response.headers.get("Server", "").lower()
    assert "python" not in response.headers.get("Server", "").lower()


@pytest.mark.parametrize(
    ("method", "path", "status"),
    [
        ("GET", "/", 200),
        ("HEAD", "/", 200),
        ("GET", "/static/app.js", 200),
        ("GET", "/static/style.css", 200),
        # The static route is public as a whole; a missing file is just missing.
        ("GET", "/static/nope.js", 404),
        # Browsers ask for it on their own, without initData (М18).
        ("GET", "/favicon.ico", 200),
        ("HEAD", "/favicon.ico", 200),
        ("GET", "/static/favicon.svg", 200),
    ],
)
async def test_public_paths_need_no_init_data_and_revalidate(client, caplog, method, path, status):
    """Public, so no 401 nor auth_failed warning; no-cache, or Telegram's
    WebView may never see a deploy's new app.js."""
    caplog.set_level(logging.DEBUG)
    response = await client.request(method, path)
    assert response.status == status
    assert response.headers["Cache-Control"] == "no-cache"
    assert_security_headers(response)
    assert "reader.auth_failed" not in caplog.text


async def test_favicon_is_the_svg_icon(client):
    for path in ("/favicon.ico", "/static/favicon.svg"):
        response = await client.get(path)
        assert response.headers["Content-Type"].startswith("image/svg+xml"), path
        assert await response.read() == (STATIC_DIR / "favicon.svg").read_bytes(), path


@pytest.mark.parametrize(
    "path",
    [
        "/nope",
        "/index.html",
        "/robots.txt",
        "/api",
        "/api/",
        "/api/nope",
        "/api/books/x/y",
        "/favicon.png",
        "/favicon.ico/x",
    ],
)
async def test_unknown_path_without_init_data_is_401(client, caplog, path):
    """Auth runs before routing: the set of routes is not open to probing."""
    caplog.set_level(logging.DEBUG)
    assert (await client.get(path)).status == 401
    assert "event=reader.auth_failed reason=missing" in caplog.text


async def test_unknown_path_with_init_data_is_404(client):
    assert (await client.get("/nope", headers=header())).status == 404


@pytest.mark.parametrize(
    "path",
    [
        "/static/../api/books",
        "/static/%2e%2e/api/books",
        "/static/%2E%2E/api/books",
        "/static/..%2fapi%2fbooks",
        "/static/%2e%2e%2fapi%2fbooks",
        "/static/./../api/books",
        "//api/books",
        "/static/../app.py",
        "/static/%2e%2e/app.py",
        "/static/..%2fapp.py",
        "/static/../../../../etc/passwd",
    ],
)
async def test_no_path_spelling_through_static_gets_past_auth(client, path):
    status, body = await raw_get(client, path)
    assert status in (401, 403, 404)
    assert TITLE not in body
    assert "def make_app" not in body


async def test_dot_segments_to_api_still_need_valid_init_data(client):
    # Whatever the server makes of the path, initData decides: with it the
    # /api answer is the user's own, without it nothing.
    status, body = await raw_get(
        client, "/static/../api/books", authorization="tma " + init_data(user_id=2)
    )
    assert status != 200
    assert TITLE not in body


# --- М3: headers -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "signed", "status"),
    [
        ("/api/books", True, 200),
        ("/api/chapters/{chapter_id}", True, 200),
        ("/api/chapters/nope", True, 404),
        # Refusals carry the same headers.
        ("/api/books", False, 401),
        ("/nope", False, 401),
    ],
)
async def test_api_answers_are_not_stored_and_carry_security_headers(
    client, chapter_id, path, signed, status
):
    """/api answers carry the user's books: no cache keeps a copy."""
    headers = header() if signed else {}
    response = await client.get(path.format(chapter_id=chapter_id), headers=headers)
    assert response.status == status
    assert response.headers["Cache-Control"] == "no-store"
    assert_security_headers(response)


def test_csp_allows_what_the_page_loads_and_nothing_else():
    directives = dict(d.split(" ", 1) for d in CONTENT_SECURITY_POLICY.split("; "))
    assert directives["default-src"] == "'none'"
    assert directives["script-src"] == "'self' https://telegram.org"
    # No inline script anywhere: only telegram-web-app.js's <style> needs inline.
    assert "unsafe-inline" not in directives["script-src"]
    assert "unsafe-eval" not in CONTENT_SECURITY_POLICY
    assert directives["connect-src"] == "'self'"
    # 🔊 plays the WAV through a blob: URL.
    assert directives["media-src"] == "blob:"
    # Breaking the web.telegram.org iframe is worse than leaving framing open.
    assert "frame-ancestors" not in directives


async def test_page_has_no_inline_script_or_style_attribute(client):
    html = await (await client.get("/")).text()
    for tag in html.split("<script")[1:]:
        assert tag.split(">", 1)[0].strip().startswith("src=")
    assert "style=" not in html
    assert "<style" not in html
    js = await (await client.get("/static/app.js")).text()
    assert "innerHTML" not in js
    assert "eval(" not in js
