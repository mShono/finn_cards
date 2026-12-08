"""Static checks on the reader's front end (plan 2026-11-20-kirjakaveri-reader):
nothing in app.js or index.html that injects HTML or runs inline code, every
API call of app.js is a route of make_app with its method, one fetch with the
`tma` header, ids in the paths encoded. Behaviour (gestures, screens, texts)
is checked by hand on the phone, not by string search."""

import re
from unittest.mock import MagicMock

import esprima
import pytest
from bot_helpers import make_settings
from test_reader import OWNER, TOKEN

from kielikaveri.reader.app import STATIC_DIR, make_app

APP_JS = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
INDEX_HTML = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

# api("api/folders"), api(`api/chapters/${id}`), request("api/tts", { body: ... }),
# request(`api/notes/${id}`, { method: "DELETE" }), api(..., { method: "PATCH", body })
CALL_RE = re.compile(
    r"""\b(api|request)\(\s*(["`])(api/[^"`]*)\2\s*"""
    r"""(?:,\s*\{\s*(?:method:\s*"([A-Z]+)"\s*,?\s*)?(body\b)?)?"""
)
# Any string or template literal starting with api/, not just api()/request()
# calls: a path kept in a constant is checked too.
PATH_RE = re.compile(r"""(["`])(api/[^"`]*)\1""")

# Every API call app.js makes: path -> methods. A new, renamed or dropped call
# (e.g. the old /api/books) fails until this table is changed on purpose.
EXPECTED_CALLS = {
    "/api/chapters/{}": {"GET"},
    "/api/lemma": {"POST"},
    "/api/lookup": {"POST"},
    "/api/tts": {"POST"},
    "/api/cards": {"POST"},
    "/api/phrase": {"POST"},
    "/api/phrase/cards": {"POST"},
    "/api/phrase/tts": {"POST"},
    "/api/learn/decks": {"GET"},
    "/api/learn/start": {"POST"},
    "/api/learn/debt": {"POST"},
    "/api/learn/review": {"POST"},
    "/api/learn/undo": {"POST"},
    "/api/learn/tts": {"POST"},
    "/api/decks": {"GET", "POST"},
    "/api/decks/{}": {"PATCH", "DELETE"},
    "/api/decks/{}/notes": {"GET"},
    "/api/notes/search": {"GET"},
    "/api/notes/{}": {"GET", "PATCH", "DELETE"},
    "/api/notes/{}/move": {"POST"},
    "/api/notes/{}/tts": {"POST"},
    "/api/folders": {"GET", "POST"},
    "/api/folders/{}": {"PATCH", "DELETE"},
    "/api/folders/{}/texts": {"GET"},
    "/api/texts": {"POST"},
    "/api/texts/{}": {"GET", "PATCH", "DELETE"},
    "/api/texts/{}/paragraphs": {"GET", "PUT"},
}

# Stub answers live in scripts/dev/*_stub.py, never in the page.
STUB_MARKERS = ("stub", "mock", "fake", "sana001", "d-general", "c-talo")

FORBIDDEN = [
    # app.js: HTML sinks and code from strings (the CSP forbids unsafe-eval).
    ("app.js", r"innerHTML"),
    ("app.js", r"outerHTML"),
    ("app.js", r"insertAdjacentHTML"),
    ("app.js", r"document\.write"),
    ("app.js", r"\beval\("),
    ("app.js", r"new Function"),
    # No style attribute (the CSP has no unsafe-inline) and no inline handlers:
    # el() turns onclick into addEventListener.
    ("app.js", r"""setAttribute\(\s*["']style"""),
    ("app.js", r"""setAttribute\(\s*["']on"""),
    ("app.js", r"javascript:"),
    # Telegram keeps tgWebAppData in the hash: writing it breaks the login.
    ("app.js", r"location\.hash"),
    ("app.js", r"pushState|replaceState"),
    *[("app.js", "(?i)" + re.escape(marker)) for marker in STUB_MARKERS],
    # index.html: only <script src=...>, nothing inline the CSP would block.
    ("index.html", r"(?i)<script(?!\s+src=)"),
    ("index.html", r"(?i)<script\b[^>]*>\s*(?!</script>)\S"),
    ("index.html", r"(?i)\son[a-z]+\s*="),
    ("index.html", r"(?i)javascript:"),
    ("index.html", r"(?i)\bstyle\s*="),
    ("index.html", r"(?i)<style"),
]
SOURCES = {"app.js": APP_JS, "index.html": INDEX_HTML}


def _canonical(path: str) -> str:
    # `${encodeURIComponent(id)}` in JS and `{chapter_id}` in aiohttp both
    # become `{}`; the query string is not part of the route.
    path = re.sub(r"\$\{[^}]*\}", "{}", path.split("?", 1)[0])
    return re.sub(r"\{[^}]*\}", "{}", path)


def _calls() -> dict[str, set[str]]:
    """Each API path app.js calls (made absolute) -> the HTTP methods used."""
    calls: dict[str, set[str]] = {}
    for _, _, path, method, body in CALL_RE.findall(APP_JS):
        method = method or ("POST" if body else "GET")
        calls.setdefault(_canonical("/" + path), set()).add(method)
    return calls


def _routes() -> dict[str, set[str]]:
    settings = make_settings(bot_token=TOKEN, whitelist_user_ids=str(OWNER))
    app = make_app(MagicMock(), settings, MagicMock())
    routes: dict[str, set[str]] = {}
    for route in app.router.routes():
        info = route.resource.get_info() if route.resource else {}
        path = info.get("path") or info.get("formatter")
        if path:
            routes.setdefault(_canonical(path), set()).add(route.method)
    return routes


@pytest.mark.parametrize(("source", "pattern"), FORBIDDEN)
def test_forbidden_patterns(source, pattern):
    match = re.search(pattern, SOURCES[source])
    assert not match, f"{source}: {match.group(0)!r}"


def test_api_calls_are_the_table_and_routes_of_make_app():
    calls = _calls()
    assert calls == EXPECTED_CALLS
    routes = _routes()
    for path, methods in calls.items():
        assert path in routes, path
        assert methods <= routes[path], (path, methods, routes[path])


def test_every_api_literal_is_a_route():
    routes = _routes()
    paths = {_canonical("/" + path) for _, path in PATH_RE.findall(APP_JS)}
    assert paths, "no api/ literals found: the regex is stale"
    assert paths <= routes.keys(), paths - routes.keys()


def test_one_fetch_with_tma_auth():
    # Every request goes through the one fetch that sends Authorization: tma <initData>.
    assert APP_JS.count("fetch(") == 1
    assert 'Authorization: "tma "' in APP_JS
    assert "XMLHttpRequest" not in APP_JS and "sendBeacon" not in APP_JS


def test_template_ids_are_encoded():
    """Every ${...} in an `api/...` path goes through encodeURIComponent; the
    query may also carry the pager's own numbers."""
    templates = re.findall(r"`(api/[^`]*)`", APP_JS)
    assert templates
    for template in templates:
        path, _, query = template.partition("?")
        for value in re.findall(r"\$\{([^}]*)\}", path):
            assert value.startswith("encodeURIComponent("), (template, value)
        for value in re.findall(r"\$\{([^}]*)\}", query):
            assert value.startswith("encodeURIComponent(") or value in (
                "NOTES_PAGE",
                "pager.loaded",
            ), (template, value)


def test_page_links_the_icon():
    assert '<link rel="icon" href="static/favicon.svg"' in INDEX_HTML


def test_audio_is_unlocked_inside_the_tap():
    # An Audio element played after an awaited fetch stayed silent in
    # Telegram: the AudioContext must be resumed in the click handler itself,
    # i.e. in a synchronous playSound (the popup's and the flashcard's 🔊),
    # before the first await.
    assert "AudioContext" in APP_JS
    assert "decodeAudioData" in APP_JS
    assert "AbortController" in APP_JS
    assert "new Audio(" not in APP_JS
    assert "async function playSound" not in APP_JS
    body = APP_JS.split("function playSound", 1)[1].split("\n}\n", 1)[0]
    assert "unlockAudio()" in body
    assert "await" not in body


def test_app_js_parses():
    """A syntax error in app.js leaves the whole reader blank: no browser runs
    in the tests, so at least the parser does. esprima knows ES2017 only (no
    ?., ??, #private): if app.js needs them, decide on node, do not rewrite."""
    esprima.parseScript(APP_JS)
