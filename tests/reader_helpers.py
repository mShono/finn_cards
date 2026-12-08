"""Shared stand-ins for the reader's API tests (tests/test_reader_*.py,
tests/test_texts.py, tests/test_e2e.py).

- `FakeOpenAI`: the one fake OpenAI client. It answers `responses.create` by
  the structured-output schema name it is asked for; a call for any other
  schema fails the test, so a test also proves which calls a request makes.
- `build_app`: the reader app on a test database, with the fake client and a
  stand-in TTS client in it.
- `holders` and `until`: the double-tap tests hold the first call at the
  fake's gate (an asyncio.Event, not a sleep) until the second request is
  waiting for the same lock.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from bot_helpers import make_settings

from kielikaveri.reader.app import LOOKUP_CLIENT, TTS_CLIENT, make_app

TOKEN = "123456:TEST"
OWNER = 1
STRANGER = 2


def response(payload: dict | None, text: str | None = None, usage: tuple[int, int] = (300, 40)):
    """What `client.responses.create` returns: the JSON of `payload`, or `text`
    as it is (a broken answer), and the token usage the reader logs."""
    tokens_in, tokens_out = usage
    return SimpleNamespace(
        output_text=text if text is not None else json.dumps(payload, ensure_ascii=False),
        output=[],
        usage=SimpleNamespace(
            input_tokens=tokens_in, output_tokens=tokens_out, total_tokens=tokens_in + tokens_out
        ),
    )


Answer = Callable[[dict], dict]


class FakeOpenAI:
    """`client.responses.create` answered by schema name.

    `answers` maps a schema name to a function of the request: it gets the
    parsed JSON input, with the whole request under "_request", and returns
    the answer's payload. `error` is raised by every call instead; `text` is
    returned as the raw output of every call (an unusable answer).
    `hold()` makes every call wait until the returned Event is set.
    """

    def __init__(
        self,
        answers: Mapping[str, Answer],
        *,
        error: Exception | None = None,
        text: str | None = None,
        usage: tuple[int, int] = (300, 40),
    ):
        self.answers = dict(answers)
        self.error = error
        self.text = text
        self.usage = usage
        self.requests: list[dict] = []
        self.arrived = asyncio.Event()
        self.gate: asyncio.Event | None = None
        self.responses = SimpleNamespace(create=self._create)
        self.models = SimpleNamespace(retrieve=AsyncMock())
        self.close = AsyncMock()

    def hold(self) -> asyncio.Event:
        """Calls wait from now on until the Event this returns is set."""
        self.gate = asyncio.Event()
        return self.gate

    def calls(self, name: str) -> list[dict]:
        return [r for r in self.requests if r["text"]["format"]["name"] == name]

    async def _create(self, **kwargs):
        self.requests.append(kwargs)
        self.arrived.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error
        name = kwargs["text"]["format"]["name"]
        assert name in self.answers, f"unexpected OpenAI call: {name}"
        if self.text is not None:
            return response(None, self.text, self.usage)
        try:
            payload = json.loads(kwargs["input"])
        except (TypeError, ValueError):
            payload = {"input": kwargs["input"]}
        payload["_request"] = kwargs
        return response(self.answers[name](payload), usage=self.usage)


def stand_in_tts():
    tts = MagicMock()
    tts.close = AsyncMock()
    return tts


def build_app(
    session_factory,
    tmp_path,
    *,
    client=None,
    tts=None,
    whitelist: str = str(OWNER),
    **overrides,
):
    """The reader app on `session_factory`. `client` is the OpenAI client
    (FakeOpenAI with no answers if None: any call fails the test), `tts` the
    speech client (a MagicMock if None); `overrides` go to Settings."""
    overrides.setdefault("reader_tts_cache_dir", str(tmp_path / "tts"))
    settings = make_settings(bot_token=TOKEN, whitelist_user_ids=whitelist, **overrides)
    app = make_app(session_factory, settings, MagicMock())
    app[LOOKUP_CLIENT] = client if client is not None else FakeOpenAI({})
    app[TTS_CLIENT] = tts if tts is not None else stand_in_tts()
    return app


def holders(locks) -> int:
    """How many requests hold or wait for any key of a KeyedLocks (its
    private count: the double-tap tests synchronise on the lock they test)."""
    return sum(locks._users.values())


async def until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    """Waits until `condition()` holds; fails the test after `timeout` s."""

    async def poll():
        while not condition():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), timeout)
