"""Warmup (reader/warmup.py) on its own: when a warm-up of the reader's
OpenAI connection is sent, with a fake clock and a fake client, no server.
Through the app (opening a chapter, /api/lemma, the log) -
tests/test_reader_speed.py."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kielikaveri.reader.warmup import WARMUP_IDLE, Warmup

MODEL = "gpt-test"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def warmup(clock):
    return Warmup(clock)


def client(retrieve=None):
    return SimpleNamespace(models=SimpleNamespace(retrieve=retrieve or AsyncMock()))


class Held:
    """models.retrieve that waits until released (or cancelled)."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False

    async def retrieve(self, model):
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    async def wait_started(self) -> None:
        await asyncio.wait_for(self.started.wait(), 5)


async def test_a_warmup_retrieves_the_model_and_marks_the_connection_warm(warmup, clock):
    fake = client()
    assert warmup.idle_seconds() is None
    assert not warmup.warm()

    await warmup.maybe_start(fake, MODEL)

    fake.models.retrieve.assert_awaited_once_with(MODEL)
    assert warmup.warm()
    assert warmup.idle_seconds() == 0
    clock.now += WARMUP_IDLE + 1
    assert not warmup.warm()


async def test_at_most_one_warmup_a_minute(warmup, clock):
    fake = client()
    await warmup.maybe_start(fake, MODEL)

    clock.now += WARMUP_IDLE - 1
    assert warmup.maybe_start(fake, MODEL) is None

    clock.now += 2
    await warmup.maybe_start(fake, MODEL)
    assert fake.models.retrieve.await_count == 2


async def test_no_warmup_right_after_an_openai_call(warmup, clock):
    """The connection is warm already: a warm-up would only cost a request."""
    fake = client()
    warmup.touch()

    assert warmup.maybe_start(fake, MODEL) is None
    clock.now += WARMUP_IDLE - 1
    assert warmup.maybe_start(fake, MODEL) is None

    clock.now += 2
    await warmup.maybe_start(fake, MODEL)
    fake.models.retrieve.assert_awaited_once()


async def test_one_warmup_in_flight_at_most(warmup, clock):
    held = Held()
    fake = client(AsyncMock(side_effect=held.retrieve))
    task = warmup.maybe_start(fake, MODEL)
    await held.wait_started()

    clock.now += WARMUP_IDLE * 10
    assert warmup.maybe_start(fake, MODEL) is None
    assert warmup.in_flight

    held.release.set()
    await task
    assert not warmup.in_flight
    assert fake.models.retrieve.await_count == 1


async def test_stop_cancels_a_warmup_in_flight(warmup):
    held = Held()
    task = warmup.maybe_start(client(AsyncMock(side_effect=held.retrieve)), MODEL)
    await held.wait_started()

    await warmup.stop()

    assert held.cancelled
    assert task.cancelled()
    assert not warmup.in_flight
    assert not warmup.warm()


async def test_a_failed_warmup_leaves_the_connection_cold(warmup):
    await warmup.maybe_start(client(AsyncMock(side_effect=RuntimeError("x"))), MODEL)

    assert not warmup.warm()
    assert warmup.idle_seconds() is None
