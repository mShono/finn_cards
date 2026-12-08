"""POST /api/tts (plan 2026-11-20-kirjakaveri-reader, "П3"): the tapped
word as WAV, cached on disk. OpenAI is a fake: no network."""

# The database and book fixtures come from test_reader_lookup; tests naming
# them as parameters "redefine" the imports for ruff.
# ruff: noqa: F811

import array
import asyncio
import io
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import openai
import pytest
import reader_helpers as helpers
from aiohttp.test_utils import TestClient, TestServer
from test_reader import header
from test_reader_lookup import (  # noqa: F401 - fixtures among them
    BOOK_TEXT_PIECES,
    KAUKANA,
    MA,
    TALOSSA,
    body,
    book,
    debug_logs,
    lookup_openai,
    make_book,
)

from kielikaveri.reader.app import TTS_LOCKS
from kielikaveri.reader.speech import (
    INSTRUCTIONS,
    SAMPLE_RATE,
    SPEECH_ATTEMPTS,
    cache_path,
    trim_silence,
)

DATA = Path(__file__).parent / "data"
# Real OpenAI answers (25.11.2026, words picked for the test, not book text),
# 24 kHz 16-bit mono PCM: gpt-4o-mini-tts saying "kaukana", and tts-1's
# empty clip for "talossa" (near-silence, peak -53 dBFS).
PCM = (DATA / "tts_speech.pcm").read_bytes()
EMPTY_PCM = (DATA / "tts_empty.pcm").read_bytes()
# What the reader serves for PCM.
WAV = trim_silence(PCM)
MODEL = "gpt-4o-mini-tts"
CALL = {
    "model": MODEL,
    "voice": "alloy",
    "input": "talossa",
    "speed": 1.0,
    "instructions": INSTRUCTIONS,
    "response_format": "pcm",
}


def samples(audio: bytes) -> array.array:
    values = array.array("h")
    values.frombytes(audio)
    return values


def wav_samples(audio: bytes) -> array.array:
    with wave.open(io.BytesIO(audio)) as file:
        assert (file.getnchannels(), file.getsampwidth(), file.getframerate()) == (
            1,
            2,
            SAMPLE_RATE,
        )
        return samples(file.readframes(file.getnframes()))


class FakeTTS:
    def __init__(
        self,
        error: Exception | None = None,
        answers: list[bytes] | None = None,
    ):
        self.gate: asyncio.Event | None = None
        self.error = error
        # Answers in turn; past the list (or without one), PCM.
        self.answers = list(answers or [])
        self.calls: list[dict] = []
        self.audio = SimpleNamespace(speech=SimpleNamespace(create=self._create))
        self.close = AsyncMock()

    def hold(self) -> asyncio.Event:
        """Calls wait from now on until the Event this returns is set."""
        self.gate = asyncio.Event()
        return self.gate

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error
        audio = self.answers.pop(0) if self.answers else PCM
        return SimpleNamespace(aread=AsyncMock(return_value=audio))


def build_app(session_factory, tts, cache_dir, **overrides):
    """The reader with `tts` as its speech client and its cache in `cache_dir`."""
    return helpers.build_app(
        session_factory,
        cache_dir,
        client=lookup_openai(),
        tts=tts,
        reader_tts_cache_dir=str(cache_dir),
        **overrides,
    )


@pytest.fixture
def cache_dir(tmp_path):
    return tmp_path / "data" / "tts_cache"


@pytest.fixture
def tts():
    return FakeTTS()


@pytest.fixture
async def client(session_factory, tts, cache_dir):
    async with TestClient(TestServer(build_app(session_factory, tts, cache_dir))) as client:
        yield client


async def post(client, payload, **header_kwargs):
    return await client.post("/api/tts", json=payload, headers=header(**header_kwargs))


async def test_tts_speaks_the_word_as_the_text_spells_it(client, book, tts, cache_dir):
    _, chapter_id, _ = book

    r = await post(client, body(chapter_id, token=TALOSSA))

    assert r.status == 200
    assert r.content_type == "audio/wav"
    assert r.headers["Cache-Control"] == "no-store"
    assert await r.read() == WAV
    [call] = tts.calls
    assert call == CALL
    path = cache_path(cache_dir, MODEL, 1.0, "talossa")
    assert path.read_bytes() == WAV
    # Written atomically: no temporary file left next to it.
    assert [p.name for p in cache_dir.iterdir()] == [path.name]


async def test_second_tts_comes_from_the_disk(client, book, tts):
    _, chapter_id, _ = book

    first = await (await post(client, body(chapter_id))).read()
    second = await (await post(client, body(chapter_id))).read()

    assert first == second == WAV
    assert len(tts.calls) == 1


async def test_an_existing_file_is_served_without_openai(client, book, tts, cache_dir):
    _, chapter_id, _ = book
    cache_dir.mkdir(parents=True)
    cache_path(cache_dir, MODEL, 1.0, "Mä").write_bytes(b"from-disk")

    r = await post(client, body(chapter_id, token=MA))

    assert await r.read() == b"from-disk"
    assert tts.calls == []


def test_file_name_depends_on_model_speed_and_text(tmp_path):
    names = {
        cache_path(tmp_path, "tts-1", 0.8, "talo").name,
        cache_path(tmp_path, "tts-2", 0.8, "talo").name,
        cache_path(tmp_path, "tts-1", 1.0, "talo").name,
        cache_path(tmp_path, "tts-1", 0.8, "Talo").name,
        cache_path(tmp_path, MODEL, 0.8, "talo").name,
    }
    assert len(names) == 5
    assert all(name.endswith(".wav") and "talo" not in name.lower() for name in names)


async def test_reader_settings_choose_the_model_and_speed(session_factory, book, cache_dir):
    _, chapter_id, _ = book
    tts = FakeTTS()
    app = build_app(
        session_factory,
        tts,
        cache_dir,
        reader_tts_model="tts-1-hd",
        reader_tts_speed=0.9,
    )
    async with TestClient(TestServer(app)) as client:
        assert (await post(client, body(chapter_id, token=TALOSSA))).status == 200

    # tts-1 models take no instructions (the API says they don't work there).
    [call] = tts.calls
    assert call == {
        "model": "tts-1-hd",
        "voice": "alloy",
        "input": "talossa",
        "speed": 0.9,
        "response_format": "pcm",
    }
    assert cache_path(cache_dir, "tts-1-hd", 0.9, "talossa").read_bytes() == WAV


def test_trim_cuts_the_silence_around_the_word_and_keeps_it_whole():
    raw = samples(PCM)
    kept = wav_samples(WAV)
    assert len(kept) < len(raw)
    # The kept part is the original's, sample for sample.
    start = raw.tobytes().index(kept.tobytes()) // 2
    assert raw[start : start + len(kept)] == kept
    # Everything cut off is quiet: no part of the word is lost.
    cut = list(raw[:start]) + list(raw[start + len(kept) :])
    assert max(map(abs, cut)) < 32768 * 10 ** (-35 / 20)
    # And something quiet is left around the word for its soft edges.
    assert max(map(abs, kept[: SAMPLE_RATE // 20])) < max(map(abs, kept))


def test_trim_keeps_a_margin_before_and_after():
    silence = b"\x00\x00" * SAMPLE_RATE  # 1 s
    beep = array.array("h", [16000, -16000] * (SAMPLE_RATE // 20)).tobytes()  # 0.1 s
    kept = wav_samples(trim_silence(silence + beep + silence))
    # 0.10 s before, the beep, 0.15 s after (to the next 10 ms window).
    assert abs(len(kept) / SAMPLE_RATE - 0.35) < 0.011
    assert kept[0] == 0 and kept[-1] == 0


def test_trim_finds_no_speech_in_openais_empty_clip():
    assert trim_silence(EMPTY_PCM) is None
    for nothing in (b"", b"\x00", b"\x00\x00" * SAMPLE_RATE):
        assert trim_silence(nothing) is None


async def test_an_empty_clip_is_retried_and_never_cached(
    session_factory, book, cache_dir, debug_logs
):
    _, chapter_id, _ = book
    tts = FakeTTS(answers=[EMPTY_PCM, PCM])
    async with TestClient(TestServer(build_app(session_factory, tts, cache_dir))) as client:
        r = await post(client, body(chapter_id, token=TALOSSA))
        assert r.status == 200
        assert await r.read() == WAV

    assert len(tts.calls) == 2
    assert cache_path(cache_dir, MODEL, 1.0, "talossa").read_bytes() == WAV
    assert "event=reader.tts_empty " in debug_logs.text
    assert "attempt=1 " in debug_logs.text


async def test_every_try_empty_is_502_and_leaves_no_file(
    session_factory, book, cache_dir, debug_logs
):
    _, chapter_id, _ = book
    tts = FakeTTS(answers=[EMPTY_PCM] * SPEECH_ATTEMPTS)
    async with TestClient(TestServer(build_app(session_factory, tts, cache_dir))) as client:
        r = await post(client, body(chapter_id, token=TALOSSA))
        assert r.status == 502
        assert await r.json() == {"reason": "openai"}
        # The next tap asks OpenAI again instead of serving silence.
        again = await post(client, body(chapter_id, token=TALOSSA))
        assert await again.read() == WAV

    assert SPEECH_ATTEMPTS == 3
    assert len(tts.calls) == SPEECH_ATTEMPTS + 1
    assert f"attempt={SPEECH_ATTEMPTS} " in debug_logs.text
    assert "error=EmptySpeechError" in debug_logs.text
    for piece in BOOK_TEXT_PIECES:
        assert piece not in debug_logs.text, piece


async def test_each_retry_goes_through_the_breaker(session_factory, book, cache_dir):
    _, chapter_id, _ = book
    tts = FakeTTS(answers=[EMPTY_PCM, PCM])
    app = build_app(session_factory, tts, cache_dir, reader_breaker_max_calls=1)
    async with TestClient(TestServer(app)) as client:
        r = await post(client, body(chapter_id, token=TALOSSA))
        assert r.status == 503
        assert await r.json() == {"reason": "rate"}

    assert len(tts.calls) == 1
    assert not cache_dir.exists() or list(cache_dir.iterdir()) == []


async def test_double_tap_makes_one_tts_call(session_factory, book, cache_dir):
    _, chapter_id, _ = book
    tts = FakeTTS()
    gate = tts.hold()
    app = build_app(session_factory, tts, cache_dir)
    async with TestClient(TestServer(app)) as client:
        taps = [asyncio.create_task(post(client, body(chapter_id))) for _ in range(2)]
        # One tap is at the model, the other waits for the file's lock.
        await helpers.until(lambda: len(tts.calls) == 2 or helpers.holders(app[TTS_LOCKS]) == 2)
        gate.set()
        first, second = await asyncio.gather(*taps)
        assert await first.read() == await second.read() == WAV

    assert len(tts.calls) == 1
    assert len(app[TTS_LOCKS]) == 0


async def test_failed_tts_leaves_no_file(session_factory, book, cache_dir):
    _, chapter_id, _ = book
    tts = FakeTTS(error=openai.APIConnectionError(request=SimpleNamespace()))
    async with TestClient(TestServer(build_app(session_factory, tts, cache_dir))) as client:
        r = await post(client, body(chapter_id))

    assert r.status == 502
    assert not cache_dir.exists() or list(cache_dir.iterdir()) == []


async def test_tts_checks_like_lookup(client, book, tts, session_factory):
    _, chapter_id, pending = book
    _, theirs, _ = await make_book(session_factory, user_id=2, title="Toinen")

    assert (await client.post("/api/tts", json=body(chapter_id))).status == 401
    assert (await client.post("/api/tts", data=b"nope", headers=header())).status == 400
    assert (await post(client, body("missing"))).status == 404
    assert (await post(client, body(theirs))).status == 404
    assert (await post(client, body(pending))).status == 409
    assert (await post(client, body(chapter_id, token=99))).status == 422
    assert tts.calls == []


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [({"reader_breaker_max_calls": 1}, "rate"), ({"reader_daily_max_calls": 1}, "daily")],
)
async def test_tts_breaker_is_503(session_factory, book, cache_dir, overrides, reason):
    _, chapter_id, _ = book
    tts = FakeTTS()
    app = build_app(session_factory, tts, cache_dir, **overrides)
    async with TestClient(TestServer(app)) as client:
        assert (await post(client, body(chapter_id, token=TALOSSA))).status == 200
        # A cache hit does not count.
        assert (await post(client, body(chapter_id, token=TALOSSA))).status == 200
        tripped = await post(client, body(chapter_id, token=KAUKANA))
        assert tripped.status == 503
        assert await tripped.json() == {"reason": reason}
    assert len(tts.calls) == 1


async def test_lookup_and_tts_share_the_reader_breaker(session_factory, book, cache_dir):
    _, chapter_id, _ = book
    tts = FakeTTS()
    app = build_app(session_factory, tts, cache_dir, reader_breaker_max_calls=1)
    async with TestClient(TestServer(app)) as client:
        lookup = await client.post("/api/lookup", json=body(chapter_id), headers=header())
        assert lookup.status == 200
        assert (await post(client, body(chapter_id))).status == 503


async def test_tts_logs_never_carry_book_text(session_factory, book, cache_dir, debug_logs):
    _, chapter_id, _ = book
    tts = FakeTTS()
    async with TestClient(TestServer(build_app(session_factory, tts, cache_dir))) as client:
        for token in (TALOSSA, MA, TALOSSA):
            assert (await post(client, body(chapter_id, token=token))).status == 200
    failing = FakeTTS(error=openai.APIConnectionError(request=SimpleNamespace()))
    async with TestClient(TestServer(build_app(session_factory, failing, cache_dir))) as client:
        assert (await post(client, body(chapter_id, token=KAUKANA))).status == 502

    text = debug_logs.text
    assert "event=reader.tts " in text
    assert "event=reader.tts_failed " in text
    for piece in BOOK_TEXT_PIECES:
        assert piece not in text, piece
    hit = [r.getMessage() for r in debug_logs.records if "cached=True" in r.getMessage()]
    assert hit and f"chapter_id={chapter_id} paragraph=0 token={TALOSSA}" in hit[0]
